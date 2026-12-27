"""Question set B: one yes/no question for each thing the command could ask for.

Set A (questions.py and plan.py) asks about words: which rooms, which kinds,
which action, and joins them in code. That join is what sends "except" commands
and two actions in one command to the fallback agent, and it can also do too
much: "turn off the living room lights and the guest room fan" names two rooms
and two kinds, and the join turns off the living room fan as well.

Set B asks about targets instead: "Does `command` ask to turn off the lights in
the Study Room?", once for each action, room and kind that the house has. Both
decision APIs score each question alone in one pass, and extra questions cost
little and add almost no time, so the model answers the whole plan and code only
reads the yes set. Numbers and times stay in code: the model only says which
kind of time or level the command has.

Set B is evaluated next to set A before the agent uses either.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Literal

from ..providers.types import Answer, Choice, Noul, NoulAnswer, Question
from .plan import Limits, said, winner
from .questions import KIND_WORDS, OTHER, Device, Home, candidates
from .rank import words

type Action = Literal["turn_on", "turn_off", "check"]
type Outcome = Literal["act", "answer", "ask", "refuse", "fallback"]

ACTIONS: tuple[Action, ...] = ("turn_on", "turn_off", "check")

# At most this many candidate devices get questions of their own. Each one asks
# once per action, so ten devices are thirty questions.
MAX_DEVICE_TARGETS = 10

# How a person says each action for each kind. "Turn on the curtains" is not
# said; "open the curtains" is.
_VERBS: dict[str, dict[Action, str]] = {
    "cover": {"turn_on": "open", "turn_off": "close"},
    "scene": {"turn_on": "activate"},
    "script": {"turn_on": "run"},
}


# "Set the dining lights to 40 percent" turns them on too, so the question about
# turning them on must say yes to it. Code reads the number.
_LEVELS: dict[tuple[str, Action], str] = {
    ("light", "turn_on"): "turn on, dim, brighten or set the brightness of",
    ("cover", "turn_on"): "open, fully or partly, or set the position of",
    ("fan", "turn_on"): "turn on or set the speed of",
}


def verbs(kind: str) -> dict[Action, str]:
    """The actions a kind supports, as a person says them. Check is always there."""
    found = _VERBS.get(kind, {"turn_on": "turn on", "turn_off": "turn off"})
    return {**found, "check": "check"}


@dataclass(frozen=True, slots=True)
class Target:
    """One thing to do: an action on a kind in a room, or on one device."""

    action: Action
    room_id: str | None = None
    kind: str | None = None
    entity_id: str | None = None


@dataclass(frozen=True, slots=True)
class Keys:
    """Which question key stands for which target. Keys carry no meaning."""

    targets: dict[str, Target]


def _phrase(action: Action, kind: str, what: str, *, one: bool = False) -> str:
    """What the command asks, as a person would say it, after "Does `command`"."""
    if action == "check":
        # "Which lights are on?" asks about every room at once, and each room's
        # question must still say yes to it.
        return (
            f"ask whether {what} {'is' if one else 'are'} on or off, open or "
            "closed, alone or as part of a wider question such as which ones are "
            "on, and change nothing"
        )
    return f"ask to {_LEVELS.get((kind, action), verbs(kind)[action])} {what}"


def input_state(
    command: str, home: Home, last: Mapping[str, object] | None = None
) -> dict[str, object]:
    """The input as one object, so each question can point at `command`."""
    heard = home.room(home.heard_in)
    state: dict[str, object] = {
        "about": "A voice command to a smart home, written by speech-to-text, which "
        "can mishear words, such as a room name heard as a similar sound.",
        "command": command,
        "heard_in_room": heard.name if heard else "unknown",
        "rooms": [
            {"name": r.name, "also_called": list(r.aliases)} if r.aliases else r.name
            for r in home.rooms
        ],
    }
    if last:
        state["last_turn"] = dict(last)
    return state


def build(command: str, home: Home) -> tuple[dict[str, Question], Keys]:
    """Set B for one command: gates, topic, when, level, and every target."""
    questions: dict[str, Question] = {
        "compound": Noul(
            "Does `command` ask for two or more different actions?",
            true="Different actions, such as turn off the lights and turn on the fan",
            false="One action, also for several rooms or devices, such as turn off "
            "the lights in the study and the foyer",
        ),
        "except": Noul(
            "Does `command` name a room or device to leave out?",
            true="It says except, but, apart from, other than or not, and what to "
            "leave out",
            false="Nothing is left out",
        ),
        "entry_or_alarm": Noul(
            "Does `command` ask to lock, unlock, open or close a door, gate, garage "
            "or lock, or to change an alarm?"
        ),
        "unknown_place": Noul(
            "Does `command` contain a word that seems to be a place or device but "
            "matches no room in `rooms`, even by a similar sound?"
        ),
        "topic": Choice(
            "What is `command` about?",
            {
                "device": "Controlling devices, or asking whether they are on, off, "
                "open or closed",
                "air_quality": "How clean the air is: PM2.5, PM10, CO2, pollution or AQI",
                "temperature": "How warm or cold it is",
                OTHER: "Anything else, such as a list, a message, the time or the "
                "weather",
            },
        ),
        "when": Choice(
            "When should `command` be done?",
            {
                "now": "Now. No time, delay, duration or condition is given",
                "after_delay": "After a delay, such as in 10 minutes",
                "at_time": "At a clock time, such as at 7 pm",
                "for_duration": "Now, and only for a set time, such as for an hour",
                "on_condition": "Only when something happens, such as when I get home",
            },
        ),
        "level": Choice(
            "Does `command` give a brightness or a position between off and full?",
            {
                "none": "No level, or fully on, off, open or closed",
                "number": "A number or a percentage, such as 40 percent",
                "low": "Dim, low, a little open, a quarter",
                "half": "Half, halfway, medium",
                "high": "Bright, mostly open, three quarters",
            },
        ),
    }
    targets: dict[str, Target] = {}
    pairs = sorted(
        {(d.room_id, d.kind) for d in home.devices if d.room_id},
        key=lambda p: ([r.id for r in home.rooms].index(p[0]), p[1]),
    )
    for room_index, kind_room in enumerate(pairs):
        room_id, kind = kind_room
        room = home.room(room_id)
        assert room is not None
        if kind in NAME_ONLY_KINDS:
            continue
        kinds = KIND_WORDS.get(kind, kind)
        also = f" (also called {', '.join(room.aliases)})" if room.aliases else ""
        what = f"the {kinds} in the {room.name}{also}"
        for action in verbs(kind):
            key = f"t_{ACTIONS.index(action)}_{room_index}"
            targets[key] = Target(action, room_id, kind)
            questions[key] = Noul(
                f"Does `command` {_phrase(action, kind, what)}? It may ask "
                "for other things too.",
                true=f"It names the {room.name} or another name of it, or a "
                f"similar sound. Or it names no room and `heard_in_room` is the "
                f"{room.name}. Or it asks about every room, such as which lights "
                "are on.",
                false=f"It names other rooms only. Or it names one particular "
                f"device, such as a floor lamp or a table light, and not the "
                f"{kinds} of a whole room.",
            )
    devices = [d for d in candidates(command, home) if not generic(d, home)]
    for index, device in enumerate(devices[:MAX_DEVICE_TARGETS]):
        room = home.room(device.room_id)
        where = f" It is in the {room.name}." if room else ""
        kinds = KIND_WORDS.get(device.kind, device.kind)
        for action in verbs(device.kind):
            key = f"d_{ACTIONS.index(action)}_{index}"
            targets[key] = Target(action, device.room_id, device.kind, device.entity_id)
            questions[key] = Noul(
                f"Does `command` "
                f"{_phrase(action, device.kind, f'the {device.name}', one=True)}? "
                "It may ask "
                "for other things too.",
                true=f"It names the {device.name}, or a close name or sound, with "
                f"or without its room.{where}",
                false=f"It names other devices only, or only the {kinds} of a "
                "whole room.",
            )
    return questions, Keys(targets)


_NUMBER_WORDS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty-five": 45,
}
_UNITS = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600}
_DURATION = re.compile(
    r"(?P<n>\d+(?:\.\d+)?|half an?|" + "|".join(_NUMBER_WORDS) + r")\s*"
    r"(?P<unit>second|sec|minute|min|hour|hr)s?\b",
    re.IGNORECASE,
)
_PERCENT = re.compile(r"(\d{1,3})\s*(?:%|percent|per cent)", re.IGNORECASE)
WORD_LEVELS = {"low": 25, "half": 50, "high": 75}


def seconds_in(text: str) -> int | None:
    """The one duration a command gives, in seconds, or None for none or several."""
    found = _DURATION.findall(text)
    if len(found) != 1:
        return None
    amount, unit = found[0]
    amount = amount.casefold()
    value = 0.5 if amount.startswith("half") else float(_NUMBER_WORDS.get(amount, amount))
    return round(value * _UNITS[unit.casefold()])


def percent_in(text: str) -> int | None:
    found = _PERCENT.findall(text)
    if len(found) != 1 or not 0 <= int(found[0]) <= 100:
        return None
    return int(found[0])


@dataclass(frozen=True, slots=True)
class TargetPlan:
    outcome: Outcome
    reason: str
    targets: tuple[Target, ...] = ()
    topic: str | None = None
    delay_s: int | None = None
    duration_s: int | None = None
    level: int | None = None
    missed: bool = False
    ask: Literal["which_room", "which_kind", "did_you_mean"] | None = None
    sound_matched: tuple[str, ...] = ()

    # The same views set A's plan has, so one evaluation set checks both.
    @property
    def action(self) -> str | None:
        actions = {t.action for t in self.targets}
        if len(actions) != 1:
            return None if not actions else "several"
        action = actions.pop()
        if action == "check":
            return "get_state"
        if action == "turn_on" and self.level is not None:
            return "set_brightness"
        return action

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted({t.kind for t in self.targets if t.kind}))

    @property
    def rooms(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(t.room_id for t in self.targets if t.room_id))

    @property
    def device(self) -> str | None:
        devices = {t.entity_id for t in self.targets if t.entity_id}
        return devices.pop() if len(devices) == 1 else None


# Switches and plugs are lights, fans or anything else, so "the switches in the
# hall" is not how a person speaks. A switch is reached by its own name only.
NAME_ONLY_KINDS = frozenset({"switch", "input_boolean"})


def generic(device: Device, home: Home) -> bool:
    """Whether the device's name says only its room and kind, as "Study light".

    The question about its room and kind already asks the same thing, and a
    second question on it only adds an answer that can disagree.
    """
    room = home.room(device.room_id)
    plain = {
        w
        for name in (
            *(room.names if room else ()),
            device.kind,
            KIND_WORDS.get(device.kind, ""),
        )
        for w in words(name)
    }
    plain |= {w.removesuffix("s") for w in plain}
    return all(w in plain for name in device.names for w in words(name))


def _counts(target: Target, home: Home) -> bool:
    if target.entity_id is None:
        return target.kind not in NAME_ONLY_KINDS
    device = next(d for d in home.devices if d.entity_id == target.entity_id)
    return not generic(device, home)


def _resolve(target: Target, home: Home) -> Target:
    """A room and kind with one device is that device."""
    if target.entity_id is not None:
        return target
    found = [
        d for d in home.devices if (d.room_id, d.kind) == (target.room_id, target.kind)
    ]
    if len(found) != 1:
        return target
    return Target(target.action, target.room_id, target.kind, found[0].entity_id)


def _lenient(target: Target) -> bool:
    # Turning lights off and asking a question cannot turn on anything that
    # should stay off, so a partial reading may act. Anything else asks first.
    return target.action == "check" or (
        target.action == "turn_off" and target.kind == "light"
    )


def plan(
    text: str, home: Home, keys: Keys, answers: Mapping[str, Answer], limits: Limits
) -> TargetPlan:
    def band(key: str) -> str:
        return limits.band(answers.get(key))

    counted = {k: t for k, t in keys.targets.items() if _counts(t, home)}
    # One thing gets one action. When "close the curtains" also scores high on
    # opening them, the stronger answer is the reading; the weaker one is the
    # model hedging on a question that shares every word but the verb.
    best: dict[tuple[str | None, str | None, str | None], float] = {}
    for key, t in counted.items():
        answer = answers.get(key)
        if isinstance(answer, NoulAnswer):
            spot = (t.room_id, t.kind, t.entity_id)
            best[spot] = max(best.get(spot, 0.0), answer.noul)

    def weaker(key: str, t: Target) -> bool:
        answer = answers.get(key)
        return (
            isinstance(answer, NoulAnswer)
            and answer.noul < best[(t.room_id, t.kind, t.entity_id)]
            and best[(t.room_id, t.kind, t.entity_id)] >= limits.yes
        )

    yes = [t for k, t in counted.items() if band(k) == "yes" and not weaker(k, t)]
    unsure = [t for k, t in counted.items() if band(k) == "unsure" and not weaker(k, t)]
    asks = any(t.action == "check" for t in yes)

    if band("entry_or_alarm") != "no" and not asks:
        return TargetPlan("refuse", "it is about a lock, a door or an alarm")

    topic = winner(answers.get("topic"), limits.choice)
    if topic in ("air_quality", "temperature"):
        return TargetPlan("answer", f"it asks about {topic}", topic=topic)
    if topic is None or topic == OTHER:
        return TargetPlan("fallback", "it is not about a device here, or not clearly")

    when = winner(answers.get("when"), limits.choice)
    delay = duration = None
    if when in ("after_delay", "for_duration"):
        seconds = seconds_in(text)
        if seconds is None:
            return TargetPlan("fallback", "a time is given that code could not read")
        delay, duration = (seconds, None) if when == "after_delay" else (None, seconds)
    elif when != "now":
        return TargetPlan("fallback", f"it is for later: {when or 'not clear when'}")

    level_kind = winner(answers.get("level"), limits.choice)
    level: int | None = None
    if level_kind == "number":
        level = percent_in(text)
        if level is None:
            return TargetPlan("fallback", "a level is given that code could not read")
    elif level_kind in WORD_LEVELS:
        level = WORD_LEVELS[level_kind]
    elif level_kind != "none":
        return TargetPlan("fallback", "whether a level is given is not clear")

    # A device named by its own name, such as the floor lamp, is the precise
    # answer. Its room and kind also say yes, since the lamp is a living room
    # light, but that would turn off every light there.
    devices = [t for t in yes if t.entity_id]
    named_rooms = {r.id for r in home.rooms if any(said(text, n) for n in r.names)}
    covered = {(t.action, t.room_id, t.kind) for t in devices}
    rooms_yes = [
        t for t in yes if not t.entity_id and (t.action, t.room_id, t.kind) not in covered
    ]
    unsure = [
        t
        for t in unsure
        if not (t.entity_id is None and (t.action, t.room_id, t.kind) in covered)
    ]
    chosen = tuple(dict.fromkeys(_resolve(t, home) for t in devices + rooms_yes))

    made = partial(
        TargetPlan, topic=topic, delay_s=delay, duration_s=duration, level=level
    )
    if unsure:
        if chosen and all(_lenient(t) for t in (*chosen, *unsure)):
            return made(
                "answer" if all(t.action == "check" for t in chosen) else "act",
                "some targets were not clear, so only the clear ones",
                targets=chosen,
                missed=True,
            )
        return made("ask", "a target is not clear", ask="which_room")
    if not chosen:
        if band("unknown_place") == "yes":
            return made(
                "ask", "a place was named that is not a room here", ask="which_room"
            )
        return made("ask", "no target is clear", ask="which_kind")

    missed = band("unknown_place") == "yes"
    sound = tuple(
        dict.fromkeys(
            t.room_id
            for t in rooms_yes
            if t.room_id and t.room_id not in named_rooms and t.room_id != home.heard_in
        )
    )
    # Every room of a kind at once is a whole-home command, which names no room.
    whole = {
        (t.action, t.kind)
        for t in rooms_yes
        if {u.room_id for u in rooms_yes if (u.action, u.kind) == (t.action, t.kind)}
        == {d.room_id for d in home.devices if d.kind == t.kind and d.room_id}
    }
    guessed = [
        t for t in rooms_yes if t.room_id in sound and (t.action, t.kind) not in whole
    ]
    if sound and missed:
        # A sound match explains the unknown word.
        missed = False
    risky = [t for t in chosen if not _lenient(t)]
    if risky and any(not _lenient(t) for t in guessed):
        return made(
            "ask",
            "a room was found by its sound only",
            ask="did_you_mean",
            targets=tuple(guessed),
            sound_matched=sound,
        )
    if risky and any((t.action, t.kind) in whole for t in risky) and not named_rooms:
        return made(
            "ask", "the whole home, for an action that asks first", ask="which_room"
        )
    if band("compound") == "yes" and len({t.action for t in chosen}) < 2:
        # Two actions were asked for and only one was found.
        missed = True
    if missed and risky:
        return made("ask", "part of the command was not found", ask="which_room")
    if band("except") == "no" and not devices:
        for room_id in named_rooms:
            if not any(t.room_id == room_id for t in chosen):
                room = home.room(room_id)
                assert room is not None
                return made(
                    "fallback", f"the {room.name} is in the text but has no target"
                )
    outcome: Outcome = "answer" if all(t.action == "check" for t in chosen) else "act"
    if outcome == "act" and asks:
        return made("fallback", "it both asks and acts")
    return made(
        outcome,
        "every target is clear",
        targets=chosen,
        missed=missed,
        sound_matched=sound,
    )

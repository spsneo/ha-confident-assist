"""What the answers to the questions in questions.py mean: the plan for one command.

Every decision is made here, before anything acts, so the second room of three
can never turn out unclear after the first is already switched. The plan is the
whole outcome: act, answer, ask, refuse or fall back. It is free of Home
Assistant, so the evaluation runner can score plans without a house.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Literal

from ..providers.types import Answer, ChoiceAnswer, NoulAnswer
from .questions import OTHER, Home, Room

type Band = Literal["yes", "unsure", "no"]
type Outcome = Literal["act", "answer", "ask", "refuse", "fallback"]

GATES = ("compound", "except", "later", "partial_position")


@dataclass(frozen=True, slots=True)
class Limits:
    """Where the yes and no bands start, and the least a choice must win by.

    Starting values from the usage notes, for Gemini Decisions 2. A model on
    another scale needs its own, from its own calibration run.
    """

    yes: float = 0.80
    no: float = 0.30
    choice: float = 0.60

    def band(self, answer: Answer | None) -> Band:
        # A sure "no" has a high confidence too, so only the yes score is read.
        if not isinstance(answer, NoulAnswer):
            return "unsure"
        if answer.noul >= self.yes:
            return "yes"
        if answer.noul <= self.no:
            return "no"
        return "unsure"


@dataclass(frozen=True, slots=True)
class Plan:
    outcome: Outcome
    # One plain sentence, for the trace: why this outcome.
    reason: str
    action: str | None = None
    topic: str | None = None
    kinds: tuple[str, ...] = ()
    # Room ids, in the home's order.
    rooms: tuple[str, ...] = ()
    device: str | None = None
    # A room taken from its sound alone, such as "manfire" for Mandir.
    sound_matched: tuple[str, ...] = ()
    # Part of the command named a place that was not found, and it was left out.
    missed: bool = False
    whole_home: bool = False
    # For an ask: what is asked.
    ask: Literal["which_room", "which_kind", "did_you_mean"] | None = None
    # How each room was read, for the trace.
    room_reading: dict[str, str] = field(default_factory=dict)


def winner(answer: Answer | None, limit: float) -> str | None:
    """The winning option, if its own probability reaches the limit.

    Not the answer's confidence: on Gemini that is the winning probability, but
    on Jev it measures how peaked the whole spread is, so 0.54 for the winner
    came back as 0.31. The winner's probability means the same on both.
    """
    if not isinstance(answer, ChoiceAnswer):
        return None
    chance = answer.probabilities.get(answer.choice, answer.confidence)
    return answer.choice if chance >= limit else None


def said(text: str, name: str) -> bool:
    """Whether the text holds the name as whole words, in any case."""
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE) is not None


def _named_in_text(text: str, room: Room) -> bool:
    return any(said(text, name) for name in room.names)


def plan(text: str, home: Home, answers: Mapping[str, Answer], limits: Limits) -> Plan:
    """Decide the whole command from its answers, in the notes' order."""

    def band(key: str) -> Band:
        return limits.band(answers.get(key))

    action = winner(answers.get("action"), limits.choice)
    if band("entry_or_alarm") != "no" and action != "get_state":
        return Plan("refuse", "it is about a lock, a door or an alarm", action=action)
    if stopped := [gate for gate in GATES if band(gate) != "no"]:
        return Plan("fallback", f"the {stopped[0]} check did not say no", action=action)

    topic = winner(answers.get("topic"), limits.choice)
    if topic in ("air_quality", "temperature"):
        return Plan("answer", f"it asks about {topic}", topic=topic)
    if topic is None or topic == OTHER:
        return Plan("fallback", "it is not about a device here, or not clearly")
    if action is None or action == OTHER:
        return Plan("fallback", "the action is not clear", topic=topic)

    rooms_by_id = {room.id: room for room in home.rooms}
    reading: dict[str, str] = {}
    named: list[str] = []
    sound: list[str] = []
    unclear: list[str] = []
    conflicts: list[str] = []
    for key, room_id in home.room_keys.items():
        room = rooms_by_id[room_id]
        in_text = _named_in_text(text, room)
        match band(key), in_text:
            case "yes", True:
                reading[room_id] = "named"
                named.append(room_id)
            case "yes", False:
                reading[room_id] = "sound match"
                sound.append(room_id)
            case "unsure", _:
                reading[room_id] = "unclear"
                unclear.append(room_id)
            case "no", True:
                reading[room_id] = "conflict"
                conflicts.append(room.name)

    if band("one_device") == "yes":
        device = winner(answers.get("device"), limits.choice)
        if device is None or device == OTHER:
            # Never the whole room in place of one device.
            return Plan(
                "fallback",
                "one device is meant, but not clearly which one",
                action=action,
                topic=topic,
                room_reading=reading,
            )
        found = next(d for d in home.devices if d.entity_id == device)
        if named and found.room_id not in named:
            return Plan(
                "fallback",
                "the device is not in the room the command names",
                action=action,
                topic=topic,
                room_reading=reading,
            )
        return Plan(
            "act" if action != "get_state" else "answer",
            "it names one device",
            action=action,
            topic=topic,
            kinds=(found.kind,),
            rooms=(found.room_id,) if found.room_id else (),
            device=device,
            room_reading=reading,
        )

    if conflicts:
        # The words say the room and the model says no: one of them is wrong.
        return Plan(
            "fallback",
            f"the {conflicts[0]} is in the text but scored no",
            action=action,
            topic=topic,
            room_reading=reading,
        )

    kinds = tuple(kind for kind in home.kinds if band(f"kind_{kind}") == "yes")
    if not kinds:
        return Plan(
            "ask",
            "no kind of device is clear",
            action=action,
            topic=topic,
            ask="which_kind",
            room_reading=reading,
        )

    # Turning lights off, and a question, are safe to do on a partial reading:
    # nothing turns on that should not. Anything else asks first.
    lenient = action == "get_state" or (action == "turn_off" and kinds == ("light",))
    missed = band("unknown_place") == "yes" and not sound
    made = partial(Plan, action=action, topic=topic, kinds=kinds, room_reading=reading)
    outcome: Outcome = "answer" if action == "get_state" else "act"

    if not named and not sound and not unclear:
        if missed:
            return made(
                "ask", "a place was named that is not a room here", ask="which_room"
            )
        if band("whole_home") == "yes":
            if lenient:
                return made(
                    outcome,
                    "it covers the whole home",
                    rooms=tuple(r.id for r in home.rooms),
                    whole_home=True,
                )
            return made(
                "ask",
                "the whole home is meant, for an action that asks first",
                ask="which_room",
                whole_home=True,
            )
        heard = home.heard_in
        if heard and any(d.room_id == heard and d.kind in kinds for d in home.devices):
            return made(
                outcome, "no room is named, so the room that heard it", rooms=(heard,)
            )
        return made("ask", "no room is named", ask="which_room")

    if unclear or missed:
        if named and lenient:
            return made(
                outcome,
                "a room was not clear, so only the named rooms",
                rooms=tuple(named + sound),
                sound_matched=tuple(sound),
                missed=True,
            )
        return made("ask", "a room is not clear", ask="which_room")

    if sound and not lenient:
        return made(
            "ask",
            "a room was found by its sound only",
            ask="did_you_mean",
            rooms=tuple(sound),
            sound_matched=tuple(sound),
        )
    order = [r.id for r in home.rooms]
    rooms = tuple(sorted(named + sound, key=order.index))
    return made(outcome, "every room is clear", rooms=rooms, sound_matched=tuple(sound))

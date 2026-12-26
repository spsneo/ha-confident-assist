"""The question set from the usage notes: one yes/no question per room and per kind.

A choice question gives one answer whose probabilities add up to 1, so a command
that names three rooms splits its score three ways, and none of them passes a
limit. A yes/no question for each room scores each one alone: the decision API
scores every question in one pass, and no question sees another.

This module builds the questions and the input text only. plan.py decides what
the answers mean. Both are free of Home Assistant, so the evaluation runner can
use them outside it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from ..providers.types import Choice, Noul, Question
from .rank import bm25, words

OTHER = "other"

# At most this many devices go in the device question, picked in code.
MAX_DEVICES = 30

# Each kind's plain words, for the input and its question. "cover" means
# nothing to a person, and the model reads the question as a person would.
KIND_WORDS: dict[str, str] = {
    "light": "lights",
    "fan": "fans",
    "air_purifier": "air purifiers",
    "cover": "curtains, blinds or shades",
    "climate": "air conditioners, heaters or thermostats",
    "media_player": "TVs, speakers or music players",
    "switch": "switches and plugs",
    "input_boolean": "switches and plugs",
    "vacuum": "vacuum cleaners",
    "scene": "scenes",
    "script": "scripts",
}

_PURIFIER = re.compile(r"purifier|air\s*clean", re.IGNORECASE)


def kind_of(domain: str, names: Sequence[str]) -> str:
    """The kind a device is spoken of as.

    An air purifier is usually a fan entity in Home Assistant, but nobody means it
    by "turn off the fans". It is its own kind.
    """
    if domain == "fan" and any(_PURIFIER.search(name) for name in names):
        return "air_purifier"
    # Two domains, one thing to a person: a helper switch is still a switch.
    if domain == "input_boolean":
        return "switch"
    return domain


@dataclass(frozen=True, slots=True)
class Room:
    id: str
    name: str
    aliases: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)

    def label(self) -> str:
        if not self.aliases:
            return self.name
        return f"{self.name} (also called {', '.join(self.aliases)})"


@dataclass(frozen=True, slots=True)
class Device:
    entity_id: str
    name: str
    kind: str
    room_id: str | None
    aliases: tuple[str, ...] = ()

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name, *self.aliases)


@dataclass(frozen=True, slots=True)
class Home:
    """What one command may know about the house: exposed devices only."""

    rooms: tuple[Room, ...]
    devices: tuple[Device, ...]
    heard_in: str | None = None
    room_keys: dict[str, str] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        # Question keys allow [A-Za-z0-9_-] and 64 characters. Home Assistant's
        # area ids fit, but a room from elsewhere may not, so those get an index.
        for index, room in enumerate(self.rooms):
            key = f"room_{room.id}"
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key):
                key = f"room_{index}"
            self.room_keys[key] = room.id

    def room(self, room_id: str | None) -> Room | None:
        return next((r for r in self.rooms if r.id == room_id), None)

    @property
    def kinds(self) -> list[str]:
        return sorted({d.kind for d in self.devices})

    def key_of(self, room_id: str) -> str:
        return next(k for k, v in self.room_keys.items() if v == room_id)


def input_text(command: str, home: Home) -> str:
    """The shared input: the command and the names in the house, no states."""
    heard = home.room(home.heard_in)
    kinds = sorted({KIND_WORDS.get(kind, kind) for kind in home.kinds})
    return "\n".join(
        [
            "A voice command to a smart home, written by speech-to-text, which "
            "can mishear words.",
            f"Command: {json.dumps(command, ensure_ascii=False)}",
            f"Heard in room: {heard.name if heard else 'unknown'}",
            f"Rooms in this home: {', '.join(r.label() for r in home.rooms)}",
            f"Device kinds in this home: {'; '.join(kinds)}",
        ]
    )


def candidates(command: str, home: Home) -> list[Device]:
    """The devices the command's words reach, best first, at most MAX_DEVICES."""

    def document(device: Device) -> list[str]:
        room = home.room(device.room_id)
        names = [*device.names, *(room.names if room else ())]
        return [w for name in names for w in words(name)]

    documents = [document(d) for d in home.devices]
    scores = bm25(words(command), documents)
    ranked = sorted(
        (i for i, s in enumerate(scores) if s > 0),
        key=lambda i: (-scores[i], home.devices[i].entity_id),
    )
    return [home.devices[i] for i in ranked[:MAX_DEVICES]]


def build(command: str, home: Home) -> dict[str, Question]:
    """Every question for one command, to send in one request."""
    questions: dict[str, Question] = {
        "compound": Noul(
            # The last sentence stops three rooms being read as three commands.
            "Does the command ask for two or more different actions, such as "
            "turning one thing on and another off? One action for several rooms "
            "is not that."
        ),
        "except": Noul("Does the command name a room or device to leave out?"),
        "later": Noul(
            "Does the command say to act at a later time, for a set time, or only "
            "if something happens?"
        ),
        "partial_position": Noul(
            "Does the command ask to open or close something only part of the way?"
        ),
        "unknown_place": Noul(
            "Does the command contain a word that seems to be a place or device "
            "but matches no room in the list, such as a misheard name?"
        ),
        "entry_or_alarm": Noul(
            "Does the command ask to lock, unlock, open or close a door, gate, "
            "garage or lock, or to change an alarm?"
        ),
        "whole_home": Noul(
            "Does the command cover the whole home, with no room named as the "
            "place to act on?"
        ),
        "topic": Choice(
            "What is the command about?",
            {
                "device": "Controlling a device, or asking if a device is on, off, "
                "open or closed",
                "air_quality": "How clean the air is: PM2.5, PM10, CO2, pollution or AQI",
                "temperature": "How warm or cold it is",
                OTHER: "Anything else",
            },
        ),
        "action": Choice(
            "What does the command ask the home to do?",
            {
                "turn_on": "Switch something on or open it",
                "turn_off": "Switch something off or close it",
                "set_brightness": "Change how bright a light is",
                "get_state": "Answer a question about a device, changing nothing",
                OTHER: "Anything else, or nothing is asked for",
            },
        ),
        "one_device": Noul(
            "Does the command name one particular device, rather than every device "
            "of a kind in a room?"
        ),
    }
    for key, room_id in home.room_keys.items():
        room = home.room(room_id)
        assert room is not None
        also = f" (also called {', '.join(room.aliases)})" if room.aliases else ""
        questions[key] = Noul(
            f"Does the command name the {room.name}{also} as a place to act on? "
            "Other rooms may be named too."
        )
    for kind in home.kinds:
        questions[f"kind_{kind}"] = Noul(
            f"Does the command ask about {KIND_WORDS.get(kind, kind)}? Other kinds "
            "may be named too."
        )
    if found := candidates(command, home):
        options: dict[str, str | None] = {}
        for device in found:
            room = home.room(device.room_id)
            where = f", in the {room.name}" if room else ""
            options[device.entity_id] = (
                f"{device.name} ({KIND_WORDS.get(device.kind, device.kind)}{where})"
            )
        options[OTHER] = "None of these devices"
        questions["device"] = Choice("Which device does the command name?", options)
    return questions

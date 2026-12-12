"""Question and answer types that every decision provider maps to.

The core uses only these types. A provider maps them to and from its own API, so
nothing outside a provider's module knows which API it talks to.

Text in a question can also be a JSON object or list, because a question often
reads better as structured parts than as one sentence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from homeassistant.exceptions import HomeAssistantError

type Content = str | Mapping[str, Any] | Sequence[Any]


@dataclass(frozen=True, slots=True)
class Noul:
    """A yes or no question, answered with a probability between 0 and 1.

    `true` and `false` say what counts as each answer, when the question alone
    leaves room for doubt.
    """

    question: Content
    true: Content | None = None
    false: Content | None = None


@dataclass(frozen=True, slots=True)
class Choice:
    """Pick one option. Each option maps to what it means, or None."""

    question: Content
    options: Mapping[str, Content | None]


@dataclass(frozen=True, slots=True)
class Score:
    """A level on an ordered scale, from 0 to len(levels) - 1."""

    question: Content
    levels: Sequence[Content]


type Question = Noul | Choice | Score


@dataclass(frozen=True, slots=True)
class NoulAnswer:
    noul: float


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    choice: str
    confidence: float
    probabilities: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ScoreAnswer:
    """The expected level, which can fall between two levels."""

    score: float
    confidence: float
    probabilities: Mapping[int, float] = field(default_factory=dict)


type Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True, slots=True)
class Decision:
    """The answers to one request, with what it cost."""

    answers: Mapping[str, Answer]
    usage: Usage
    model: str | None = None


class ProviderError(HomeAssistantError):
    """A provider could not answer. `reply` is what the server said, if anything."""

    def __init__(self, reply: str = "") -> None:
        super().__init__(reply)
        self.reply = reply


class ProviderAuthError(ProviderError):
    """The provider rejected the credentials."""


class ProviderNotFoundError(ProviderError):
    """The server answered, but has nothing at that address or for that model."""


class ProviderUnavailableError(ProviderError):
    """The provider could not be reached, or answered with an error."""


class ProviderSettingsError(ProviderError):
    """A setting is missing or wrong before anything is sent.

    `field` is the form field to mark, and `error` the translation key under
    config.error.
    """

    def __init__(self, field: str, error: str) -> None:
        super().__init__()
        self.field = field
        self.error = error

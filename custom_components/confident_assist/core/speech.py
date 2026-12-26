"""What the agent says, in the language the pipeline speaks.

Home Assistant's intents act and stop: the sentence the default agent speaks
comes from response templates that run only for sentences it matched itself. So
this renders the same templates from home-assistant-intents, written by the
people who translate Assist, and adds the short status answers.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from homeassistant.const import ATTR_DEVICE_CLASS
from homeassistant.core import HomeAssistant, State
from homeassistant.exceptions import TemplateError
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent as ha_intent
from homeassistant.helpers import template, translation
from homeassistant.util import language as language_util

from ..const import DOMAIN
from . import status
from .interpret import ACTIONS, Interpretation
from .snapshot import HomeSnapshot

_LOGGER = logging.getLogger(__name__)


# Used when a translation is missing, so a missing key is still a sentence rather
# than a blank reply. A test keeps these the same as strings.json.
LINES: Mapping[str, str] = {
    "not_understood": "Sorry, I did not understand that.",
    "whole_house": (
        "That would affect the whole house. Say which room or which device you mean."
    ),
    "which_kind": (
        "Which kind of thing do you mean? Say the lights, or the switches, or name "
        "a room."
    ),
    "intent_failed": "Sorry, that did not work.",
    "already_on": "{name} is already on.",
    "already_off": "{name} is already off.",
    "done": "Done.",
    "query_not_found": "I could not find that.",
    "budget_spent": (
        "Not enough of the daily token budget is left for that, so I cannot do it today."
    ),
    "auth_failed": (
        "The decision API refused the API key. Check it in the Confident Assist settings."
    ),
    "unavailable": "The decision API did not answer. Try again in a moment.",
    "which_device": "Do you mean {first} or {second}?",
    # Several remembered devices run one intent each, and Home Assistant has no
    # sentence for a set it never saw whole.
    "many_turned_on": "Turned on {names}.",
    "many_turned_off": "Turned off {names}.",
    "many_toggled": "Toggled {names}.",
    "many_opening": "Opening {names}.",
    "many_closing": "Closing {names}.",
    "many_brightness": "Set {names} to {level}%.",
}


async def async_lines(hass: HomeAssistant, language: str) -> dict[str, str]:
    """The agent's own lines, in the language the pipeline is speaking.

    The intents localise their own replies, so anything this agent says itself
    has to be localised here, or a Dutch pipeline answers in English. Home
    Assistant words two of these lines in every language home-assistant-intents
    carries, so a language this integration does not translate still hears them
    in its own language. Our own wording wins wherever we have it.
    """
    ours = await translation.async_get_translations(hass, language, "common", [DOMAIN])
    # The cache loads English under every language, so a language with no
    # translation of ours comes back as the English text. Two equal dictionaries
    # tell those apart.
    shipped = None
    if not language_util.matches(language, {"en"}) and ours == (
        await translation.async_get_translations(hass, "en", "common", [DOMAIN])
    ):
        shipped = await async_shipped(hass, language)
    lines = {}
    for key, fallback in LINES.items():
        text = None
        if shipped is not None and (name := SHIPPED_SENTENCE.get(key)):
            text = shipped.errors.get(name)
        lines[key] = text or ours.get(f"component.{DOMAIN}.common.{key}", fallback)
    return lines


async def async_status_lines(hass: HomeAssistant, language: str) -> dict[str, str]:
    """The short answers' sentences, as strings.json words them."""
    ours = await translation.async_get_translations(hass, language, "common", [DOMAIN])
    return {
        key: ours.get(f"component.{DOMAIN}.common.{key}", text)
        for key, text in status.LINES.items()
    }


# A template that compares the state against an English word writes the state word
# itself, in its own language. Hand it a translated one and every branch falls
# through. Measured against home-assistant-intents 2026.8.28: 3 of the 47 templates
# do this, Polish, Russian and Thai.
_COMPARES_STATE = re.compile(r"""==\s*['"](?:on|off|open|closed|locked|unlocked)['"]""")

# Home Assistant words these two in all 63 languages the intents package carries,
# against the 13 this integration translates. Saying what stock Assist says is the
# same choice the state answer makes.
SHIPPED_SENTENCE = {"not_understood": "no_intent", "intent_failed": "handle_error"}


@dataclass(frozen=True, slots=True)
class Shipped:
    """One language's share of home-assistant-intents."""

    state_answer: str | None
    writes_the_state_word: bool
    temperature_answer: str | None
    errors: Mapping[str, str]
    # The sentences for each action intent, keyed by the response name the default
    # agent's own sentence data picks.
    action_answers: Mapping[str, Mapping[str, str]]


# Read once per language, keyed by the language that was asked for rather than the
# variant it matched, so "it" and "it-IT" cost one load each. None means the
# package carries nothing for it and this agent falls back to English.
SHIPPED: dict[str, Shipped | None] = {}


def _load_shipped(language: str) -> Shipped | None:
    """Read one language out of home-assistant-intents, in the executor.

    The package ships the answer template for a state question and the error
    sentences, both written by the people who translate the rest of Assist. Polish
    inflects the adjective by the last letter of the device name, Russian writes the
    state word in Russian, and German turns 21.5 into 21,5 Grad. None of that could
    be got right from a string table of this integration's own, and all of it reaches
    languages this integration does not translate.
    """
    try:
        from home_assistant_intents import (
            get_intents,
            get_languages,
        )
    except ImportError:  # pragma: no cover - the conversation integration installs it
        return None
    matches = language_util.matches(language, set(get_languages()))
    if not matches:
        return None
    intents = get_intents(matches[0])
    if not intents:
        return None
    responses = intents.get("responses", {})
    answer = responses.get("intents", {}).get("HassGetState", {}).get("one")
    if not isinstance(answer, str):
        answer = None
    # German keys its one sentence current_temperature, every other language default.
    temperatures = (
        responses.get("intents", {}).get(ha_intent.INTENT_GET_TEMPERATURE) or {}
    )
    temperature = temperatures.get("default") or temperatures.get("current_temperature")
    return Shipped(
        state_answer=answer,
        writes_the_state_word=bool(answer and _COMPARES_STATE.search(answer)),
        temperature_answer=temperature if isinstance(temperature, str) else None,
        errors={
            key: text
            for key, text in responses.get("errors", {}).items()
            if isinstance(text, str) and text.strip()
        },
        action_answers={
            intent_type: {
                key: text
                for key, text in (
                    responses.get("intents", {}).get(intent_type) or {}
                ).items()
                if isinstance(text, str) and text.strip()
            }
            for intent_type in ACTIONS.values()
        },
    )


async def async_shipped(hass: HomeAssistant, language: str) -> Shipped | None:
    """What home-assistant-intents carries for a language, loaded once."""
    if language not in SHIPPED:
        SHIPPED[language] = await hass.async_add_executor_job(_load_shipped, language)
    return SHIPPED[language]


async def _state_word(hass: HomeAssistant, state: State, language: str) -> str | None:
    """Home Assistant's own word for this state, or None when it has none.

    The three keys `async_translate_state` reads, in its order: the entity's own
    translation key, then the device class, then the domain's default. That helper
    cannot be called here, because it reads `hass.config.language`, which is the
    language of the user interface and not the one this pipeline speaks.

    The device class layer is what makes a door answer "aperto" rather than
    "acceso", and a motion sensor "rilevato" rather than "on".

    Lower case, because the shipped words are interface labels and are capitalised
    for a badge. The finished sentence gets its first letter back below.
    """
    domain = state.domain
    entry = er.async_get(hass).async_get(state.entity_id)
    if entry is not None and entry.translation_key is not None:
        own = await translation.async_get_translations(
            hass, language, "entity", {entry.platform}
        )
        key = (
            f"component.{entry.platform}.entity.{domain}"
            f".{entry.translation_key}.state.{state.state}"
        )
        if word := own.get(key):
            return word.lower()
    words = await translation.async_get_translations(
        hass, language, "entity_component", {domain}
    )
    if (device_class := state.attributes.get(ATTR_DEVICE_CLASS)) is not None:
        key = f"component.{domain}.entity_component.{device_class}.state.{state.state}"
        if word := words.get(key):
            return word.lower()
    word = words.get(f"component.{domain}.entity_component._.state.{state.state}")
    return word.lower() if word else None


class _SpokenState(template.TemplateState):
    """A state whose `state_with_unit` reads in the language being spoken.

    The answer templates reach the state only through this property, so one
    substitution here turns "Luce Tavolo è off" into "Luce Tavolo è spento" without
    touching the sentence. A numeric state has no translation, so a sensor keeps
    its rounded value and its unit.
    """

    __slots__ = ("_word",)

    def __init__(self, hass: HomeAssistant, state: State, word: str | None) -> None:
        """Carry the translated word, or None to leave the state as it is."""
        super().__init__(hass, state)
        self._word = word

    @property
    def state_with_unit(self) -> str:
        """The state in the spoken language, or Home Assistant's own formatting."""
        if self._word is None:
            return super().state_with_unit
        return self._word


async def render_state_answer(
    hass: HomeAssistant,
    matched: list[State],
    unmatched: list[State],
    language: str,
) -> str | None:
    """The sentence the default agent would have said, or None if it cannot."""
    shipped = await async_shipped(hass, language)
    if shipped is None or shipped.state_answer is None:
        return None
    words: dict[str, str | None] = {}
    if not shipped.writes_the_state_word:
        for state in (*matched, *unmatched):
            words[state.entity_id] = await _state_word(hass, state, language)

    def spoken(state: State) -> _SpokenState:
        return _SpokenState(hass, state, words.get(state.entity_id))

    answer = template.Template(shipped.state_answer, hass)
    query = {
        "matched": [spoken(state) for state in matched],
        "unmatched": [spoken(state) for state in unmatched],
    }
    parts = []
    for state in matched:
        try:
            rendered = answer.async_render(
                {
                    "slots": {"name": state.name},
                    "state": spoken(state),
                    "query": query,
                },
                parse_result=False,
            )
        except TemplateError as err:
            _LOGGER.debug("the %s state answer did not render: %s", language, err)
            return None
        # The templates are written over several lines and indented. The default
        # agent collapses that the same way before speaking it.
        sentence = " ".join(str(rendered).split())
        if not sentence:
            continue
        # Brazilian Portuguese answers with the state alone and Russian answers
        # "Выключено", both without the name, because the default agent reaches this
        # template only after the user named one device. Several answers in a row
        # need the name back or they say nothing about which device is which.
        if len(matched) > 1 and state.name.casefold() not in sentence.casefold():
            sentence = f"{state.name}: {sentence}"
        # Every template capitalises the device name, so a sentence that starts with
        # the state word instead, as the Brazilian Portuguese one does, would start
        # in lower case. Only the first character moves: `str.capitalize` would lower
        # the rest of the sentence.
        parts.append(sentence[0].upper() + sentence[1:])
    return ", ".join(parts) if parts else None


class _Reading(template.TemplateState):
    """A state whose `state` is its number, where it is one."""

    __slots__ = ("_reading",)

    def __init__(self, hass: HomeAssistant, state: State, reading: float | None) -> None:
        """Carry the number, or None to leave the state as it is."""
        super().__init__(hass, state)
        self._reading = reading

    # State has a plain state attribute. TemplateStateBase makes it a property with
    # the same ignore, so this one follows it.
    @property
    def state(self) -> Any:  # type: ignore[override]
        """The number, or the state string when it is not one."""
        return super().state if self._reading is None else self._reading


async def render_temperature_answer(
    hass: HomeAssistant, state: State, language: str
) -> str | None:
    """The temperature as the default agent would say it, or None if it cannot.

    The template reads current_temperature from a climate device and the state
    from a sensor, and writes the unit and the decimal sign of the language. A
    sensor's state is a string, and the Hungarian template writes only a number: the
    default agent answered a 24.8 sensor with "Nem várt eredmény: 24.8". So a
    sensor's state goes in as a number, as a climate device gives it.
    """
    shipped = await async_shipped(hass, language)
    if shipped is None or shipped.temperature_answer is None:
        return None
    try:
        reading: float | None = float(state.state)
    except ValueError:
        reading = None
    try:
        rendered = template.Template(shipped.temperature_answer, hass).async_render(
            {"slots": {}, "state": _Reading(hass, state, reading)},
            parse_result=False,
        )
    except TemplateError as err:
        _LOGGER.debug("the %s temperature answer did not render: %s", language, err)
        return None
    return " ".join(str(rendered).split()) or None


# One kind of device across a room or the whole house. The names differ between
# languages: English writes light_all and Polish lights_all.
_AREA_RESPONSES = {"light": ("lights_area",), "fan": ("fans_area",)}
_FLOOR_RESPONSES = {"light": ("lights_floor",)}
_ALL_RESPONSES = {"light": ("light_all", "lights_all"), "fan": ("fan_all",)}
# Domains whose own sentence fits a room as well as one device. English's default
# names the device from a table that has no cover, so a room of curtains came back
# as "Turned on None"; its cover sentence is "Opening".
_DOMAIN_RESPONSES = ("cover", "valve", "lock")

_SLOT_REFERENCE = re.compile(r"slots\.(\w+)")


def _response_keys(
    intent_type: str, slots: Mapping[str, Any], domain: str | None
) -> tuple[str, ...]:
    """The response names to try, closest first, for what this command did.

    The default agent reads the name from the sentence it matched. This agent has
    no sentence, so it reads the same thing off the slots it sent.
    """
    if intent_type == "HassLightSet":
        return ("brightness",)
    kinds = slots.get("domain", {}).get("value") or []
    kind = kinds[0] if len(kinds) == 1 else None
    closest: tuple[str, ...]
    if "area" in slots:
        closest = _AREA_RESPONSES.get(kind or "", ())
    elif "floor" in slots:
        closest = _FLOOR_RESPONSES.get(kind or "", ())
    elif slots.get("name", {}).get("value") == "all":
        closest = _ALL_RESPONSES.get(kind or "", ())
    elif domain is not None:
        # A scene is activated rather than turned on, and German says "Licht
        # eingeschaltet" for one light, where English has no sentence of its own.
        closest = (domain,)
    else:
        closest = ()
    if kind in _DOMAIN_RESPONSES and kind not in closest:
        closest = (*closest, kind)
    return (*closest, "default")


async def render_action_answer(
    hass: HomeAssistant,
    response: ha_intent.IntentResponse,
    intent_type: str | None,
    slots: Mapping[str, Any],
    language: str,
) -> str | None:
    """The sentence the default agent says after the same action, or None.

    `async_handle` does the action and says nothing, and the Assist dialog shows no
    reply at all for an empty one. The default agent's words come from the same
    package as the state answers, written by the people who translate Assist.
    None when the package has nothing that fits, and the agent says "Done." instead.
    """
    shipped = await async_shipped(hass, language)
    if shipped is None or intent_type is None:
        return None
    answers = shipped.action_answers.get(intent_type, {})
    states = [*response.matched_states, *response.unmatched_states]
    first = states[0] if states else None
    # The name slot is the device's own name, as the model picked it. "all" is not a
    # name to say back.
    speech_slots = {
        key: value["value"]
        for key, value in slots.items()
        if key in ("name", "area", "floor")
        and isinstance(value.get("value"), str)
        and value["value"] != "all"
    } | response.speech_slots
    for key in _response_keys(
        intent_type, slots, first.domain if first is not None else None
    ):
        text = answers.get(key)
        if text is None:
            continue
        # German says "{{ slots.name }} eingeschaltet". Rendered for a room, with no
        # name to put there, that is a sentence that starts with a blank.
        if any(name not in speech_slots for name in _SLOT_REFERENCE.findall(text)):
            continue
        try:
            rendered = template.Template(text, hass).async_render(
                {
                    "slots": speech_slots,
                    "state": template.TemplateState(hass, first) if first else None,
                    "query": {
                        "matched": [
                            template.TemplateState(hass, state)
                            for state in response.matched_states
                        ],
                        "unmatched": [
                            template.TemplateState(hass, state)
                            for state in response.unmatched_states
                        ],
                    },
                },
                parse_result=False,
            )
        except TemplateError as err:
            _LOGGER.debug(
                "the %s answer for %s did not render: %s", key, intent_type, err
            )
            continue
        sentence = " ".join(str(rendered).split())
        # A default that names the device from a table of domains renders a domain
        # missing from it as None. "Turned on None" is worse than "Done."
        if sentence and sentence.split()[-1] != "None":
            return sentence
    return None


# What a device is called in a short answer, by domain. A cover goes by its device
# class instead, so curtains are curtains and blinds are blinds.
_NOUNS = {
    "light": "light",
    "switch": "switch",
    "input_boolean": "switch",
    "fan": "fan",
    "cover": "cover",
    "valve": "valve",
    "lock": "lock",
}


def _noun(domain: str, states: Sequence[State]) -> str | None:
    """What these devices of one domain are called in a sentence, or None."""
    noun = _NOUNS.get(domain)
    if noun == "cover":
        classes = {state.attributes.get(ATTR_DEVICE_CLASS) for state in states}
        if len(classes) == 1 and isinstance(kind := classes.pop(), str):
            noun = kind.replace("_", " ")
    return noun


def many_answer(
    decision: Interpretation,
    acted: Sequence[State],
    snapshot: HomeSnapshot,
    lines: Mapping[str, str],
) -> str | None:
    """The agent's own sentence for one action run on each remembered device.

    lines holds the agent's lines and the status lines, which join the names.
    None for an action it has no sentence for. The reply is then the one Home
    Assistant's intent gave, and not "Done.", which only a reply with no sentence
    of its own falls back to.
    """
    if not acted:
        return None
    covers = all(state.domain == "cover" for state in acted)
    if decision.intent_type == "HassLightSet":
        if "brightness" not in decision.slots:
            return None
        key = "many_brightness"
    elif decision.action == "turn_on":
        key = "many_opening" if covers else "many_turned_on"
    elif decision.action == "turn_off":
        key = "many_closing" if covers else "many_turned_off"
    elif decision.action == "toggle":
        key = "many_toggled"
    else:
        return None
    rooms = {
        described.area if (described := snapshot.by_id(state.entity_id)) else None
        for state in acted
    }
    # One room in scope goes unsaid, as in a status answer: "shelf and study table".
    area_names = [room] if len(rooms) == 1 and (room := rooms.pop()) else []
    names = [
        status.short_name(
            state.name, area_names, _noun(state.domain, [state]) or state.domain
        )
        for state in acted
    ]
    level = decision.slots.get("brightness", {}).get("value", "")
    return lines[key].format(names=status.spoken_list(names, lines), level=level)


def status_answer(
    decision: Interpretation,
    response: ha_intent.IntentResponse,
    lines: Mapping[str, str],
) -> tuple[str, list[State]] | None:
    """The short answer to a state question and the devices it is about, or None
    to keep the full list.

    None for a question about one named device, for "what is the status", for a
    state the decision API was not sure was asked, and for devices whose state has no
    yes or no in it. Each of those keeps the sentence every state question had before.
    """
    if (
        decision.shape in (None, status.Shape.ONE, status.Shape.LIST)
        or decision.asked_state is None
    ):
        return None
    # A device named on its own is the one-device answer, word for word.
    if "name" in decision.slots:
        return None
    shape = status.Shape(decision.shape)
    asked = status.Bucket(decision.asked_state)
    states = [*response.matched_states, *response.unmatched_states]
    if not status.fits(asked, states):
        return None
    # Nothing in scope is said as that, not as a no: "I don't see any fans".
    domains = {state.domain for state in states} or set(
        decision.slots.get("domain", {}).get("value", [])
    )
    if len(domains) != 1 or (noun := _noun(domains.pop(), states)) is None:
        return None
    if decision.rooms:
        rooms = decision.rooms
    elif "area" in decision.slots:
        rooms = [decision.slots["area"]["value"]]
    else:
        rooms = []
    return (
        status.answer(shape, asked, states, noun=noun, area_names=rooms, lines=lines),
        status.about(shape, asked, states),
    )


async def speak_the_answer(
    hass: HomeAssistant,
    response: ha_intent.IntentResponse,
    intent_type: str,
    language: str,
    say: dict[str, str],
) -> None:
    """Say what a state question found, in the language the pipeline is speaking.

    `HassGetState` fills in the matched states and stops. The spoken sentence is
    normally written by the default agent's response templates, which run only for
    sentences the default agent itself matched, so routing the intent here leaves a
    correct answer nobody hears. This renders the same template the default agent
    would have used. An English sentence is the last resort, for a language the
    intents package does not carry.
    """
    if response.response_type is not ha_intent.IntentResponseType.QUERY_ANSWER:
        return
    if response.speech:
        return
    matched = response.matched_states
    if not matched:
        response.async_set_speech(say["query_not_found"])
        return
    if intent_type == ha_intent.INTENT_GET_TEMPERATURE:
        spoken = await render_temperature_answer(hass, matched[0], language)
        if spoken is None:
            temperature = matched[0].attributes.get("current_temperature")
            spoken = f"{matched[0].state if temperature is None else temperature} degrees"
        response.async_set_speech(spoken)
        return
    spoken = await render_state_answer(
        hass, list(matched), list(response.unmatched_states), language
    )
    if spoken is None:
        spoken = ", ".join(f"{state.name} is {state.state}" for state in matched) + "."
    response.async_set_speech(spoken)

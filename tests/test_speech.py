"""The edges of what the agent says: templates that fail, and words it lacks.

Each test sets one language's share of home-assistant-intents by hand, so a
template can be made to fail on purpose.
"""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import patch

import pytest
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import intent as ha_intent

from custom_components.confident_assist.core import speech
from custom_components.confident_assist.core.speech import (
    SHIPPED,
    Shipped,
    render_action_answer,
    render_state_answer,
    render_temperature_answer,
    speak_the_answer,
)

LANGUAGE = "xx"
BROKEN = "{{ 1 / 0 }}"


def shipped(**fields: object) -> Shipped:
    base: dict[str, object] = {
        "state_answer": None,
        "writes_the_state_word": False,
        "temperature_answer": None,
        "errors": {},
        "action_answers": {},
    }
    return Shipped(**(base | fields))  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def clean_cache() -> Iterator[None]:
    yield
    SHIPPED.pop(LANGUAGE, None)


def lamp(state: str = "on") -> State:
    return State("light.lamp", state, {"friendly_name": "Lamp"})


def test_a_language_the_package_lists_but_cannot_load_has_nothing() -> None:
    with (
        patch("home_assistant_intents.get_languages", return_value=[LANGUAGE]),
        patch("home_assistant_intents.get_intents", return_value=None),
    ):
        assert speech._load_shipped(LANGUAGE) is None


async def test_an_entity_with_its_own_state_word_says_it(hass: HomeAssistant) -> None:
    er.async_get(hass).async_get_or_create(
        "light", "acme", "lamp", suggested_object_id="lamp", translation_key="glow"
    )
    words = {"component.acme.entity.light.glow.state.on": "Glowing"}

    async def translations(*args: object, **kwargs: object) -> dict[str, str]:
        return words

    with patch.object(speech.translation, "async_get_translations", translations):
        assert await speech._state_word(hass, lamp(), "en") == "glowing"


async def test_a_state_template_that_fails_gives_nothing(hass: HomeAssistant) -> None:
    SHIPPED[LANGUAGE] = shipped(state_answer=BROKEN)
    assert await render_state_answer(hass, [lamp()], [], LANGUAGE) is None


async def test_a_state_template_that_says_nothing_gives_nothing(
    hass: HomeAssistant,
) -> None:
    SHIPPED[LANGUAGE] = shipped(state_answer="{{ '' }}")
    assert await render_state_answer(hass, [lamp()], [], LANGUAGE) is None


async def test_a_temperature_template_that_fails_gives_nothing(
    hass: HomeAssistant,
) -> None:
    SHIPPED[LANGUAGE] = shipped(temperature_answer=BROKEN)
    sensor = State("sensor.hall", "21.5")
    assert await render_temperature_answer(hass, sensor, LANGUAGE) is None


async def test_an_action_with_no_intent_says_nothing(hass: HomeAssistant) -> None:
    response = ha_intent.IntentResponse(language="en")
    assert await render_action_answer(hass, response, None, {}, "en") is None


async def test_a_sentence_missing_a_slot_or_failing_is_skipped(
    hass: HomeAssistant,
) -> None:
    SHIPPED[LANGUAGE] = shipped(
        action_answers={
            ha_intent.INTENT_TURN_ON: {
                # Tried first for a light, and it needs a name the slots lack.
                "light": "{{ slots.name }} on",
                "default": BROKEN,
            }
        }
    )
    response = ha_intent.IntentResponse(language=LANGUAGE)
    response.async_set_states([lamp()])
    assert (
        await render_action_answer(hass, response, ha_intent.INTENT_TURN_ON, {}, LANGUAGE)
        is None
    )


def test_no_domain_and_no_target_tries_only_the_default() -> None:
    assert speech._response_keys(ha_intent.INTENT_TURN_ON, {}, None) == ("default",)


async def test_an_action_answer_is_not_respoken_as_a_state(
    hass: HomeAssistant,
) -> None:
    response = ha_intent.IntentResponse(language="en")
    response.response_type = ha_intent.IntentResponseType.ACTION_DONE
    await speak_the_answer(hass, response, ha_intent.INTENT_TURN_ON, "en", {})
    assert response.speech == {}


async def test_a_question_that_found_nothing_says_so(hass: HomeAssistant) -> None:
    response = ha_intent.IntentResponse(language="en")
    response.response_type = ha_intent.IntentResponseType.QUERY_ANSWER
    await speak_the_answer(
        hass,
        response,
        ha_intent.INTENT_GET_STATE,
        "en",
        {"query_not_found": "I could not find that."},
    )
    assert response.speech["plain"]["speech"] == "I could not find that."

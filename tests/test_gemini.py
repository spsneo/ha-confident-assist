"""The Gemini Decisions provider, against a fake of its REST API."""

from __future__ import annotations

from typing import Any

import aiohttp
import pytest
from homeassistant.config_entries import SOURCE_USER
from homeassistant.const import CONF_API_KEY, CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant.test_util.aiohttp import AiohttpClientMocker

from custom_components.confident_assist.const import CONF_DECISION_PROVIDER, DOMAIN
from custom_components.confident_assist.providers.decision.gemini import (
    DEFAULT_MODEL,
    GEMINI,
    URL,
    GeminiDecision,
)
from custom_components.confident_assist.providers.types import (
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    ProviderAuthError,
    ProviderNotFoundError,
    ProviderSettingsError,
    ProviderUnavailableError,
    Score,
    ScoreAnswer,
    Usage,
)

KEY = "gemini-test-key"

QUESTIONS = {
    "action": Choice(
        "What should happen?",
        {"turn_on": "Switch something on", "turn_off": None},
    ),
    "compound": Noul(
        {"question": "More than one command?", "examples": ["lights on and fan off"]},
        true="Two or more",
        false="One",
    ),
    "later": Noul("Is it for later?"),
    "level": Score("Which level?", ["0%", "50%", "100%"]),
}

ANSWERS = {
    "action": {
        "type": "choice",
        "choice": "turn_on",
        "probabilities": {"turn_on": 0.93, "turn_off": 0.07},
        "confidence": 0.93,
    },
    "compound": {"type": "noul", "noul": 0.04, "confidence": 0.96},
    "later": {"type": "noul", "noul": 0.01, "confidence": 0.99},
    "level": {
        "type": "score",
        "score": 1.8,
        "legend": {"0": "0%", "1": "50%", "2": "100%"},
        "probabilities": {"0": 0.0, "1": 0.2, "2": 0.8},
        "confidence": 0.8,
    },
    # A type this provider does not know is dropped, not an error.
    "where": {"type": "box", "boxes": []},
}

USAGE = {
    "total_input_tokens": 324,
    "input_tokens_by_modality": [{"modality": "text", "tokens": 324}],
    "total_output_tokens": 0,
    "total_tokens": 324,
}


async def _provider(hass: HomeAssistant, **settings: Any) -> GeminiDecision:
    provider = await GEMINI.create(hass, {CONF_API_KEY: KEY, **settings})
    assert isinstance(provider, GeminiDecision)
    return provider


async def test_a_request_sends_every_question_in_the_api_shape(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(URL, json={"answers": ANSWERS, "usage": USAGE})
    provider = await _provider(hass)

    decision = await provider.ask({"command": "turn on the lamp"}, QUESTIONS)

    _, _, body, headers = aioclient_mock.mock_calls[0]
    assert headers == {"x-goog-api-key": KEY}
    assert body == {
        "model": DEFAULT_MODEL,
        "input": '{"command": "turn on the lamp"}',
        "questions": {
            "action": {
                "type": "choice",
                "instructions": "What should happen?",
                "criteria": {"turn_on": "Switch something on", "turn_off": ""},
            },
            "compound": {
                "type": "noul",
                "instructions": '{"question": "More than one command?", '
                '"examples": ["lights on and fan off"]}',
                "criteria": {
                    "true_description": "Two or more",
                    "false_description": "One",
                },
            },
            "later": {"type": "noul", "instructions": "Is it for later?"},
            "level": {
                "type": "score",
                "instructions": "Which level?",
                "criteria": ["0%", "50%", "100%"],
            },
        },
    }
    assert decision.answers == {
        "action": ChoiceAnswer("turn_on", 0.93, {"turn_on": 0.93, "turn_off": 0.07}),
        "compound": NoulAnswer(0.04),
        "later": NoulAnswer(0.01),
        "level": ScoreAnswer(1.8, 0.8, {0: 0.0, 1: 0.2, 2: 0.8}),
    }
    assert decision.usage == Usage(input_tokens=324, output_tokens=0)
    assert decision.model == DEFAULT_MODEL


async def test_the_model_can_be_changed(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(URL, json={"answers": {}})
    provider = await _provider(hass, **{CONF_MODEL: "gemini-decision-1"})

    decision = await provider.ask({}, {"later": QUESTIONS["later"]})

    assert aioclient_mock.mock_calls[0][2]["model"] == "gemini-decision-1"
    # No usage in the answer counts as nothing spent, not an error.
    assert decision.usage == Usage(0, 0)


@pytest.mark.parametrize(
    ("status", "reply", "error"),
    [
        (
            400,
            '{"error": {"message": "API key not valid. Please pass a valid API key."}}',
            ProviderAuthError,
        ),
        (403, "Permission denied", ProviderAuthError),
        (404, "models/nothing is not found", ProviderNotFoundError),
        (400, '{"error": {"code": "safety"}}', ProviderUnavailableError),
        (503, "Overloaded", ProviderUnavailableError),
    ],
)
async def test_an_error_status_maps_to_a_provider_error(
    hass: HomeAssistant,
    aioclient_mock: AiohttpClientMocker,
    status: int,
    reply: str,
    error: type[Exception],
) -> None:
    aioclient_mock.post(URL, status=status, text=reply)
    provider = await _provider(hass)

    with pytest.raises(error) as raised:
        await provider.ask({}, QUESTIONS)

    assert raised.value.reply == reply  # type: ignore[attr-defined]


@pytest.mark.parametrize("exc", [TimeoutError(), aiohttp.ClientError("reset")])
async def test_no_answer_is_unavailable(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker, exc: Exception
) -> None:
    aioclient_mock.post(URL, exc=exc)
    provider = await _provider(hass)

    with pytest.raises(ProviderUnavailableError):
        await provider.ask({}, QUESTIONS)


async def test_an_answer_of_the_wrong_shape_is_unavailable(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(URL, json={"answers": {"later": {"type": "noul"}}})
    provider = await _provider(hass)

    with pytest.raises(ProviderUnavailableError, match="Unexpected answer"):
        await provider.ask({}, QUESTIONS)


async def test_the_estimate_grows_with_the_request(hass: HomeAssistant) -> None:
    provider = await _provider(hass)

    small = provider.estimate_tokens({}, {"later": QUESTIONS["later"]})
    large = provider.estimate_tokens({"command": "x" * 280}, QUESTIONS)

    assert 0 < small < large
    assert large - small >= 100


async def test_setup_needs_a_key(hass: HomeAssistant) -> None:
    with pytest.raises(ProviderSettingsError) as raised:
        await GEMINI.create(hass, {})
    assert raised.value.field == CONF_API_KEY


async def test_setup_picks_gemini_checks_the_key_then_asks_for_the_fallback(
    hass: HomeAssistant, aioclient_mock: AiohttpClientMocker
) -> None:
    aioclient_mock.post(
        URL,
        json={"answers": {"probe": {"type": "noul", "noul": 0.99}}, "usage": USAGE},
    )
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["step_id"] == "user"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_DECISION_PROVIDER: "gemini"}
    )
    assert result["step_id"] == "decision"
    assert {str(k) for k in result["data_schema"].schema} == {CONF_API_KEY, CONF_MODEL}

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_API_KEY: KEY}
    )
    assert result["type"] is FlowResultType.FORM
    assert result["step_id"] in ("fallback", "fallback_provider")
    # One billed probe.
    assert len(aioclient_mock.mock_calls) == 1

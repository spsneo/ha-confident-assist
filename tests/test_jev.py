"""The Jev decision provider, through the real SDK over a fake transport."""

from __future__ import annotations

import json

import httpx2
import pytest
from homeassistant.const import CONF_API_KEY, CONF_MODEL, CONF_URL
from homeassistant.core import HomeAssistant

from custom_components.confident_assist.providers.decision.jev import (
    CONF_ENDPOINT,
    JEV,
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
)

from .conftest import API_KEY, FakeApi, answered

QUESTIONS = {
    "action": Choice(
        "What should happen?",
        {"turn_on": "Switch something on", "turn_off": None},
    ),
    "compound": Noul(
        {"question": "More than one command?"},
        true="Two or more",
        false="One",
    ),
    "level": Score("Which level?", ["0%", "50%", "100%"]),
}

ANSWERS = {
    "action": {
        "type": "choice",
        "choice": "turn_on",
        "confidence": 0.93,
        "probabilities": {"turn_on": 0.93, "turn_off": 0.07},
    },
    "compound": {"type": "noul", "noul": 0.04},
    "level": {
        "type": "score",
        "score": 1.8,
        "confidence": 0.8,
        "legend": {"0": "0%", "1": "50%", "2": "100%"},
        "probabilities": {"0": 0.0, "1": 0.2, "2": 0.8},
    },
    # A box needs an image this agent never sends; it is dropped, not an error.
    "where": {
        "type": "box",
        "box": {"top": 0, "bottom": 1, "left": 0, "right": 1},
        "confidence": None,
    },
}

SETTINGS = {CONF_ENDPOINT: "typesafe", CONF_API_KEY: API_KEY}


async def test_questions_and_answers_map_both_ways(
    hass: HomeAssistant, api: FakeApi
) -> None:
    api.reply = lambda request: answered(ANSWERS, input_tokens=278)
    provider = await JEV.create(hass, SETTINGS)

    decision = await provider.ask({"command": "turn on the lamp"}, QUESTIONS)

    body = api.body()
    assert body["state"] == {"command": "turn on the lamp"}
    assert body["model"] == "jev-latest"
    assert body["questions"] == {
        "action": {
            "type": "choice",
            "instructions": "What should happen?",
            "criteria": {"turn_on": "Switch something on", "turn_off": None},
        },
        "compound": {
            "type": "noul",
            "instructions": {"question": "More than one command?"},
            "criteria": {"true": "Two or more", "false": "One"},
        },
        "level": {
            "type": "score",
            "instructions": "Which level?",
            "criteria": ["0%", "50%", "100%"],
        },
    }
    assert api.requests[-1].headers["authorization"] == f"Bearer {API_KEY}"
    assert decision.answers == {
        "action": ChoiceAnswer("turn_on", 0.93, {"turn_on": 0.93, "turn_off": 0.07}),
        "compound": NoulAnswer(0.04),
        "level": ScoreAnswer(1.8, 0.8, {0: 0.0, 1: 0.2, 2: 0.8}),
    }
    assert decision.usage.input_tokens == 278
    assert decision.model == "jev-1.14.0"
    await provider.async_close()


async def test_a_noul_with_no_criteria_sends_none(
    hass: HomeAssistant, api: FakeApi
) -> None:
    provider = await JEV.create(hass, SETTINGS)
    await provider.ask({"text": "ok"}, {"probe": Noul("Is this English?")})
    assert api.body()["questions"] == {
        "probe": {"type": "noul", "instructions": "Is this English?"}
    }


async def test_the_estimate_is_above_the_body_size_in_tokens(
    hass: HomeAssistant, api: FakeApi
) -> None:
    """2.8 bytes per token over-estimates a body billed at about 3 to 4."""
    provider = await JEV.create(hass, SETTINGS)
    state = {"command": "turn on the lamp"}
    estimate = provider.estimate_tokens(state, QUESTIONS)
    await provider.ask(state, QUESTIONS)
    body_bytes = len(json.dumps(api.body()).encode())
    assert body_bytes / 4 < estimate
    assert estimate == pytest.approx(body_bytes / 2.8, abs=2)


@pytest.mark.parametrize(
    ("endpoint", "base_url", "model"),
    [
        ("typesafe", "https://api.typesafe.ai", "jev-latest"),
        ("subq", "https://api.subq.ai", "subq-snap-preview"),
        ("openrouter", "https://openrouter.ai/api", "~typesafe/jev-latest"),
    ],
)
async def test_each_endpoint_has_its_address_and_model(
    hass: HomeAssistant, api: FakeApi, endpoint: str, base_url: str, model: str
) -> None:
    provider = await JEV.create(hass, {CONF_ENDPOINT: endpoint, CONF_API_KEY: API_KEY})
    await provider.async_validate()
    assert str(api.requests[-1].url) == f"{base_url}/v1/systemone"
    assert api.body()["model"] == model


async def test_address_and_model_can_be_overridden(
    hass: HomeAssistant, api: FakeApi
) -> None:
    provider = await JEV.create(
        hass,
        {
            CONF_ENDPOINT: "local",
            CONF_URL: "http://192.0.2.10:8000/",
            CONF_MODEL: "jev-mini",
        },
    )
    await provider.async_validate()
    assert str(api.requests[-1].url) == "http://192.0.2.10:8000/v1/systemone"
    assert api.body()["model"] == "jev-mini"
    # The SDK refuses an empty key, and a server of your own may take none.
    assert api.clients[-1]["api_key"] == "none"


async def test_settings_errors_come_before_any_request(
    hass: HomeAssistant, api: FakeApi
) -> None:
    with pytest.raises(ProviderSettingsError) as err:
        await JEV.create(hass, {CONF_ENDPOINT: "typesafe"})
    assert (err.value.field, err.value.error) == (CONF_API_KEY, "key_required")

    with pytest.raises(ProviderSettingsError) as err:
        await JEV.create(hass, {CONF_ENDPOINT: "local"})
    assert (err.value.field, err.value.error) == (CONF_URL, "url_required")

    # A key the API could never accept is refused by the SDK as it is built.
    with pytest.raises(ProviderAuthError):
        await JEV.create(hass, {CONF_ENDPOINT: "typesafe", CONF_API_KEY: "has space"})
    assert api.requests == []


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (401, ProviderAuthError),
        (403, ProviderAuthError),
        (404, ProviderNotFoundError),
        (422, ProviderNotFoundError),
        (500, ProviderUnavailableError),
    ],
)
async def test_server_errors_map_to_provider_errors(
    hass: HomeAssistant, api: FakeApi, status: int, error: type[Exception]
) -> None:
    api.reply = lambda request: httpx2.Response(status, json={"detail": "nope"})
    provider = await JEV.create(hass, SETTINGS)
    with pytest.raises(error) as raised:
        await provider.async_validate()
    assert "nope" in str(raised.value)


async def test_a_dropped_connection_is_unavailable(
    hass: HomeAssistant, api: FakeApi
) -> None:
    def drop(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused", request=request)

    api.reply = drop
    provider = await JEV.create(hass, SETTINGS)
    with pytest.raises(ProviderUnavailableError):
        await provider.async_validate()
    # One retry, not the SDK's default two with backoff: a voice command waits.
    assert len(api.requests) == 2

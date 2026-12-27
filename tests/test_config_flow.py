"""The setup form, reauth, reconfigure and the options form."""

from __future__ import annotations

import dataclasses
from typing import Any
from unittest.mock import patch

import httpx2
import pytest
from homeassistant.config_entries import SOURCE_USER
from homeassistant.const import CONF_API_KEY, CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType
from pytest_homeassistant.common import MockConfigEntry

from custom_components.confident_assist.const import (
    CONF_ALLOW_WHOLE_HOME,
    CONF_DAILY_TOKEN_BUDGET,
    CONF_DECISION_PROVIDER,
    CONF_FALLBACK_AGENT,
    CONF_FALLBACK_PROVIDER,
    CONF_MIN_CONFIDENCE,
    DOMAIN,
)
from custom_components.confident_assist.providers.decision.jev import (
    CONF_ENDPOINT,
    JEV,
)
from custom_components.confident_assist.providers.fallback.ha_agent import HA_AGENT

from .conftest import API_KEY, DATA, FALLBACK, OPTIONS, FakeApi

# A second provider of each kind, so the forms that pick one are shown.
TWO_FALLBACKS = {"ha_agent": HA_AGENT, "other": HA_AGENT}
TWO_DECISIONS = {"jev": JEV, "other": JEV}
FALLBACK_REGISTRY = "custom_components.confident_assist.config_flow.FALLBACK_PROVIDERS"
DECISION_REGISTRY = "custom_components.confident_assist.config_flow.DECISION_PROVIDERS"

JEV_INPUT = {CONF_ENDPOINT: "typesafe", CONF_API_KEY: API_KEY}


@pytest.fixture(autouse=True)
def only_jev() -> Any:
    """Most tests here are about the Jev form, so the picker is skipped."""
    with patch.dict(DECISION_REGISTRY, {"jev": JEV}, clear=True):
        yield


def _suggested(result: Any, key: str) -> Any:
    marker = next(k for k in result["data_schema"].schema if k == key)
    return (marker.description or {}).get("suggested_value")


async def test_setup_checks_the_key_then_asks_for_the_fallback(
    hass: HomeAssistant, api: FakeApi
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    assert result["step_id"] == "decision"

    result = await hass.config_entries.flow.async_configure(result["flow_id"], JEV_INPUT)
    assert result["step_id"] == "fallback"
    # One billed probe, and the client it used is closed again.
    assert len(api.requests) == 1

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_FALLBACK_AGENT: FALLBACK}
    )
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["title"] == "Confident Assist"
    assert result["data"] == {CONF_DECISION_PROVIDER: "jev", **JEV_INPUT}
    assert result["options"] == OPTIONS


@pytest.mark.parametrize(
    ("status", "error"),
    [(401, "invalid_auth"), (404, "not_found"), (503, "cannot_connect")],
)
async def test_a_failed_check_shows_what_the_server_said(
    hass: HomeAssistant, api: FakeApi, status: int, error: str
) -> None:
    api.reply = lambda request: httpx2.Response(status, json={"detail": "said no"})
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(result["flow_id"], JEV_INPUT)
    assert result["type"] is FlowResultType.FORM
    assert result["errors"] == {"base": error}
    assert "said no" in result["description_placeholders"]["reply"]
    # What was typed stays in the form.
    assert _suggested(result, CONF_API_KEY) == API_KEY


async def test_a_missing_key_marks_the_field_and_sends_nothing(
    hass: HomeAssistant, api: FakeApi
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_ENDPOINT: "typesafe"}
    )
    assert result["errors"] == {CONF_API_KEY: "key_required"}
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_ENDPOINT: "local"}
    )
    assert result["errors"] == {CONF_URL: "url_required"}
    assert api.requests == []


async def test_a_key_the_api_never_accepts_is_invalid_auth(
    hass: HomeAssistant, api: FakeApi
) -> None:
    result = await hass.config_entries.flow.async_init(
        DOMAIN, context={"source": SOURCE_USER}
    )
    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_ENDPOINT: "typesafe", CONF_API_KEY: "has space"}
    )
    assert result["errors"] == {"base": "invalid_auth"}
    assert api.requests == []


async def test_a_client_that_cannot_be_built_is_cannot_connect(
    hass: HomeAssistant, api: FakeApi
) -> None:
    from custom_components.confident_assist.providers.types import (
        ProviderUnavailableError,
    )

    async def broken(hass: HomeAssistant, settings: Any) -> Any:
        raise ProviderUnavailableError("no route")

    with patch(DECISION_REGISTRY, {"jev": dataclasses.replace(JEV, create=broken)}):
        result = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], JEV_INPUT
        )
    assert result["errors"] == {"base": "cannot_connect"}


async def test_setup_with_two_providers_of_each_kind_asks_which(
    hass: HomeAssistant, api: FakeApi
) -> None:
    with (
        patch(FALLBACK_REGISTRY, TWO_FALLBACKS),
        patch(DECISION_REGISTRY, TWO_DECISIONS),
    ):
        result = await hass.config_entries.flow.async_init(
            DOMAIN, context={"source": SOURCE_USER}
        )
        assert result["step_id"] == "user"
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_DECISION_PROVIDER: "other"}
        )
        assert result["step_id"] == "decision"
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], JEV_INPUT
        )
        assert result["step_id"] == "fallback_provider"
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {CONF_FALLBACK_PROVIDER: "other"}
        )
        assert result["step_id"] == "fallback"
        result = await hass.config_entries.flow.async_configure(result["flow_id"], {})
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert result["data"][CONF_DECISION_PROVIDER] == "other"
    assert result["options"] == {CONF_FALLBACK_PROVIDER: "other"}


async def test_reauth_takes_a_new_key(
    hass: HomeAssistant, loaded: MockConfigEntry, api: FakeApi
) -> None:
    result = await loaded.start_reauth_flow(hass)
    assert result["step_id"] == "reauth_confirm"
    assert _suggested(result, CONF_API_KEY) == API_KEY

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_ENDPOINT: "typesafe", CONF_API_KEY: "new-key"}
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.ABORT
    assert result["reason"] == "reauth_successful"
    assert loaded.data[CONF_API_KEY] == "new-key"
    assert api.clients[-1]["api_key"] == "new-key"


async def test_reconfigure_moves_to_another_endpoint(
    hass: HomeAssistant, loaded: MockConfigEntry, api: FakeApi
) -> None:
    result = await loaded.start_reconfigure_flow(hass)
    assert result["step_id"] == "reconfigure"

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"], {CONF_ENDPOINT: "openrouter", CONF_API_KEY: "openrouter-key"}
    )
    await hass.async_block_till_done()
    assert result["reason"] == "reconfigure_successful"
    assert loaded.data == {
        CONF_DECISION_PROVIDER: "jev",
        CONF_ENDPOINT: "openrouter",
        CONF_API_KEY: "openrouter-key",
    }
    assert str(api.requests[-1].url) == "https://openrouter.ai/api/v1/systemone"


async def test_options_change_the_agent_and_reload(
    hass: HomeAssistant, loaded: MockConfigEntry
) -> None:
    result = await hass.config_entries.options.async_init(loaded.entry_id)
    assert result["step_id"] == "fallback"
    assert _suggested(result, CONF_FALLBACK_AGENT) == FALLBACK

    result = await hass.config_entries.options.async_configure(
        result["flow_id"], {CONF_FALLBACK_AGENT: "conversation.other"}
    )
    assert result["step_id"] == "settings"
    defaults = {key.schema: key.default() for key in result["data_schema"].schema}
    assert defaults == {
        CONF_MIN_CONFIDENCE: 0.6,
        CONF_ALLOW_WHOLE_HOME: False,
        CONF_DAILY_TOKEN_BUDGET: 0,
    }

    result = await hass.config_entries.options.async_configure(
        result["flow_id"],
        {
            CONF_MIN_CONFIDENCE: 0.75,
            CONF_ALLOW_WHOLE_HOME: True,
            CONF_DAILY_TOKEN_BUDGET: 50000.0,
        },
    )
    await hass.async_block_till_done()
    assert result["type"] is FlowResultType.CREATE_ENTRY
    assert loaded.options == {
        CONF_FALLBACK_PROVIDER: "ha_agent",
        CONF_FALLBACK_AGENT: "conversation.other",
        CONF_MIN_CONFIDENCE: 0.75,
        CONF_ALLOW_WHOLE_HOME: True,
        CONF_DAILY_TOKEN_BUDGET: 50000,
    }
    assert loaded.data == DATA
    assert loaded.runtime_data.budget.limit == 50000


async def test_options_switching_provider_starts_its_form_empty(
    hass: HomeAssistant, loaded: MockConfigEntry
) -> None:
    with patch(FALLBACK_REGISTRY, TWO_FALLBACKS):
        result = await hass.config_entries.options.async_init(loaded.entry_id)
        assert result["step_id"] == "init"
        result = await hass.config_entries.options.async_configure(
            result["flow_id"], {CONF_FALLBACK_PROVIDER: "other"}
        )
        assert result["step_id"] == "fallback"
        assert _suggested(result, CONF_FALLBACK_AGENT) is None

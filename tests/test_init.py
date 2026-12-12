"""Setting up and removing an entry."""

from __future__ import annotations

from unittest.mock import patch

from homeassistant.config_entries import ConfigEntryState
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from pytest_homeassistant.common import MockConfigEntry
from typesafe_sdk import TypeSafeAPIConnectionError

from .conftest import DATA, FakeApi


async def test_setup_sends_nothing_and_unload_closes_the_client(
    hass: HomeAssistant, loaded: MockConfigEntry, api: FakeApi
) -> None:
    assert loaded.state is ConfigEntryState.LOADED
    # Setup costs no tokens: the config flow already checked the key.
    assert api.requests == []
    client = loaded.runtime_data.decision._client  # type: ignore[attr-defined]
    assert await hass.config_entries.async_unload(loaded.entry_id)
    assert loaded.state is ConfigEntryState.NOT_LOADED
    assert client._http_client.is_closed


async def test_a_bad_stored_key_asks_to_sign_in_again(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    hass.config_entries.async_update_entry(entry, data={**DATA, CONF_API_KEY: ""})
    assert not await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.SETUP_ERROR
    flows = hass.config_entries.flow.async_progress_by_handler(entry.domain)
    assert [flow["context"]["source"] for flow in flows] == ["reauth"]


async def test_a_provider_that_cannot_start_retries_later(
    hass: HomeAssistant, entry: MockConfigEntry
) -> None:
    with patch(
        "custom_components.confident_assist.providers.decision.jev.ts.AsyncTypeSafeClient",
        side_effect=TypeSafeAPIConnectionError("no route"),
    ):
        assert not await hass.config_entries.async_setup(entry.entry_id)
    assert entry.state is ConfigEntryState.SETUP_RETRY

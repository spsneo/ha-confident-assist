"""Confident Assist: an Assist agent that gets things done right, with confidence."""

from __future__ import annotations

from dataclasses import dataclass

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady

from .const import CONF_DECISION_PROVIDER, CONF_FALLBACK_PROVIDER, DOMAIN
from .providers import (
    DECISION_PROVIDERS,
    FALLBACK_PROVIDERS,
    DecisionProvider,
    FallbackProvider,
)
from .providers.types import ProviderAuthError, ProviderError, ProviderSettingsError

PLATFORMS = [Platform.CONVERSATION]


@dataclass(slots=True)
class RuntimeData:
    decision: DecisionProvider
    fallback: FallbackProvider


type ConfidentAssistConfigEntry = ConfigEntry[RuntimeData]


async def async_setup_entry(
    hass: HomeAssistant, entry: ConfidentAssistConfigEntry
) -> bool:
    # Building the provider sends nothing, so setup costs no tokens. The config
    # flow checked the settings with one billed request already.
    decision_info = DECISION_PROVIDERS[entry.data[CONF_DECISION_PROVIDER]]
    try:
        decision = await decision_info.create(hass, entry.data)
    except (ProviderAuthError, ProviderSettingsError) as err:
        raise ConfigEntryAuthFailed(
            translation_domain=DOMAIN, translation_key="auth_failed"
        ) from err
    except ProviderError as err:
        raise ConfigEntryNotReady(
            translation_domain=DOMAIN,
            translation_key="setup_failed",
            translation_placeholders={"reply": err.reply},
        ) from err

    fallback_info = FALLBACK_PROVIDERS[entry.options[CONF_FALLBACK_PROVIDER]]
    entry.runtime_data = RuntimeData(
        decision=decision,
        fallback=await fallback_info.create(hass, entry.options),
    )
    entry.async_on_unload(decision.async_close)
    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    entry.async_on_unload(entry.add_update_listener(_async_reload))
    return True


async def async_unload_entry(
    hass: HomeAssistant, entry: ConfidentAssistConfigEntry
) -> bool:
    return await hass.config_entries.async_unload_platforms(entry, PLATFORMS)


async def _async_reload(hass: HomeAssistant, entry: ConfidentAssistConfigEntry) -> None:
    """New options mean a new provider, so the entry starts again."""
    await hass.config_entries.async_reload(entry.entry_id)

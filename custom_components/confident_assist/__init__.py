"""Confident Assist: an Assist agent that gets things done right, with confidence."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import Platform
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ConfigEntryAuthFailed, ConfigEntryNotReady

from .const import (
    CONF_DAILY_TOKEN_BUDGET,
    CONF_DECISION_PROVIDER,
    CONF_FALLBACK_PROVIDER,
    DOMAIN,
    TRACE_LENGTH,
)
from .core.budget import Budget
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
    budget: Budget
    # The latest decisions, newest first, for diagnostics.
    traces: deque[dict[str, Any]] = field(
        default_factory=lambda: deque(maxlen=TRACE_LENGTH)
    )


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

    # Options saved without a provider key, as by an automation, mean the first.
    fallback_info = FALLBACK_PROVIDERS[
        entry.options.get(CONF_FALLBACK_PROVIDER, next(iter(FALLBACK_PROVIDERS)))
    ]
    budget = Budget(
        hass, entry.entry_id, int(entry.options.get(CONF_DAILY_TOKEN_BUDGET, 0))
    )
    await budget.async_load()
    entry.runtime_data = RuntimeData(
        decision=decision,
        fallback=await fallback_info.create(hass, entry.options),
        budget=budget,
    )
    entry.async_on_unload(decision.async_close)
    # A delayed write is the only copy of the day's spend, and an unload or a
    # reload inside its window would lose it.
    entry.async_on_unload(budget.async_flush)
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

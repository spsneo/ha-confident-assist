"""Set up Confident Assist from the UI.

Setup asks for a decision provider and then a fallback provider. A kind with
only one provider skips its picker. The decision provider's settings live in
the entry's data, because they hold the API key; the fallback's live in options.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

import probatio as vol
from homeassistant.config_entries import (
    SOURCE_REAUTH,
    SOURCE_RECONFIGURE,
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import selector

from .const import (
    CONF_ALLOW_WHOLE_HOME,
    CONF_DAILY_TOKEN_BUDGET,
    CONF_DECISION_PROVIDER,
    CONF_FALLBACK_PROVIDER,
    CONF_MIN_CONFIDENCE,
    DEFAULT_MIN_CONFIDENCE,
    DOMAIN,
)
from .providers import DECISION_PROVIDERS, FALLBACK_PROVIDERS, ProviderInfo
from .providers.types import (
    ProviderAuthError,
    ProviderError,
    ProviderNotFoundError,
    ProviderSettingsError,
)

_LOGGER = logging.getLogger(__name__)


def _picker(key: str, options: list[str], current: str) -> vol.Schema:
    return vol.Schema(
        {
            vol.Required(key, default=current): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=options,
                    translation_key=key,
                    mode=selector.SelectSelectorMode.LIST,
                )
            )
        }
    )


async def _check_decision(
    hass: HomeAssistant, info: ProviderInfo[Any], settings: Mapping[str, Any]
) -> tuple[dict[str, str], str]:
    """Form errors and the server's reply, after one small request."""
    try:
        provider = await info.create(hass, settings)
    except ProviderSettingsError as err:
        return {err.field: err.error}, ""
    except ProviderAuthError as err:
        return {"base": "invalid_auth"}, err.reply
    except ProviderError as err:
        return {"base": "cannot_connect"}, err.reply
    try:
        await provider.async_validate()
    except ProviderAuthError as err:
        return {"base": "invalid_auth"}, err.reply
    except ProviderNotFoundError as err:
        return {"base": "not_found"}, err.reply
    except ProviderError as err:
        _LOGGER.warning("Setup check failed: %s", err.reply)
        return {"base": "cannot_connect"}, err.reply
    finally:
        await provider.async_close()
    return {}, ""


class ConfidentAssistConfigFlow(ConfigFlow, domain=DOMAIN):
    VERSION = 1

    def __init__(self) -> None:
        self._decision = next(iter(DECISION_PROVIDERS))
        self._fallback = next(iter(FALLBACK_PROVIDERS))
        self._data: dict[str, Any] = {}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Pick the decision provider. Skipped while there is only one."""
        if user_input is not None:
            self._decision = user_input[CONF_DECISION_PROVIDER]
            return await self.async_step_decision()
        if len(DECISION_PROVIDERS) == 1:
            return await self.async_step_decision()
        return self.async_show_form(
            step_id="user",
            data_schema=_picker(
                CONF_DECISION_PROVIDER, list(DECISION_PROVIDERS), self._decision
            ),
        )

    async def async_step_decision(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        return await self._decision_form("decision", user_input, {})

    async def async_step_reauth(self, entry_data: Mapping[str, Any]) -> ConfigFlowResult:
        self._decision = entry_data[CONF_DECISION_PROVIDER]
        return await self.async_step_reauth_confirm()

    async def async_step_reauth_confirm(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        return await self._decision_form(
            "reauth_confirm", user_input, self._get_reauth_entry().data
        )

    async def async_step_reconfigure(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        entry = self._get_reconfigure_entry()
        self._decision = entry.data[CONF_DECISION_PROVIDER]
        return await self._decision_form("reconfigure", user_input, entry.data)

    async def _decision_form(
        self,
        step_id: str,
        user_input: dict[str, Any] | None,
        current: Mapping[str, Any],
    ) -> ConfigFlowResult:
        """One form for setup, reauth and reconfigure: the provider's own."""
        info = DECISION_PROVIDERS[self._decision]
        errors: dict[str, str] = {}
        reply = ""
        if user_input is not None:
            settings = {CONF_DECISION_PROVIDER: self._decision, **user_input}
            errors, reply = await _check_decision(self.hass, info, settings)
            if not errors:
                if self.source == SOURCE_REAUTH:
                    return self.async_update_reload_and_abort(
                        self._get_reauth_entry(), data=settings
                    )
                if self.source == SOURCE_RECONFIGURE:
                    return self.async_update_reload_and_abort(
                        self._get_reconfigure_entry(), data=settings
                    )
                self._data = settings
                return await self.async_step_fallback_provider()
            current = user_input
        return self.async_show_form(
            step_id=step_id,
            data_schema=info.schema(self.hass, current),
            errors=errors,
            description_placeholders={"reply": reply},
        )

    async def async_step_fallback_provider(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Pick the fallback provider. Skipped while there is only one."""
        if user_input is not None:
            self._fallback = user_input[CONF_FALLBACK_PROVIDER]
            return await self.async_step_fallback()
        if len(FALLBACK_PROVIDERS) == 1:
            return await self.async_step_fallback()
        return self.async_show_form(
            step_id="fallback_provider",
            data_schema=_picker(
                CONF_FALLBACK_PROVIDER, list(FALLBACK_PROVIDERS), self._fallback
            ),
        )

    async def async_step_fallback(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        info = FALLBACK_PROVIDERS[self._fallback]
        if user_input is not None:
            return self.async_create_entry(
                title="Confident Assist",
                data=self._data,
                options={CONF_FALLBACK_PROVIDER: self._fallback, **user_input},
            )
        return self.async_show_form(
            step_id="fallback", data_schema=info.schema(self.hass, {})
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        return ConfidentAssistOptionsFlow()


def _settings_schema(options: Mapping[str, Any]) -> vol.Schema:
    return vol.Schema(
        {
            vol.Required(
                CONF_MIN_CONFIDENCE,
                default=options.get(CONF_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=0, max=1, step=0.05, mode=selector.NumberSelectorMode.SLIDER
                )
            ),
            vol.Required(
                CONF_ALLOW_WHOLE_HOME,
                default=options.get(CONF_ALLOW_WHOLE_HOME, False),
            ): selector.BooleanSelector(),
            vol.Required(
                CONF_DAILY_TOKEN_BUDGET,
                default=options.get(CONF_DAILY_TOKEN_BUDGET, 0),
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=0, step=1000, mode=selector.NumberSelectorMode.BOX
                )
            ),
        }
    )


class ConfidentAssistOptionsFlow(OptionsFlow):
    """Change the fallback and how the agent acts.

    The decision provider changes through reconfigure.
    """

    def __init__(self) -> None:
        self._provider: str | None = None
        self._fallback: dict[str, Any] = {}

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        current = self.config_entry.options.get(
            CONF_FALLBACK_PROVIDER, next(iter(FALLBACK_PROVIDERS))
        )
        if user_input is not None:
            self._provider = user_input[CONF_FALLBACK_PROVIDER]
            return await self.async_step_fallback()
        if len(FALLBACK_PROVIDERS) == 1:
            self._provider = current
            return await self.async_step_fallback()
        return self.async_show_form(
            step_id="init",
            data_schema=_picker(
                CONF_FALLBACK_PROVIDER, list(FALLBACK_PROVIDERS), current
            ),
        )

    async def async_step_fallback(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        assert self._provider is not None
        info = FALLBACK_PROVIDERS[self._provider]
        if user_input is not None:
            self._fallback = {CONF_FALLBACK_PROVIDER: self._provider, **user_input}
            return await self.async_step_settings()
        # A provider's settings only carry over when the provider stays the same.
        previous: Mapping[str, Any] = self.config_entry.options
        if previous.get(CONF_FALLBACK_PROVIDER) != self._provider:
            previous = {}
        return self.async_show_form(
            step_id="fallback", data_schema=info.schema(self.hass, previous)
        )

    async def async_step_settings(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """How sure the agent must be, what it may do, and what it may spend."""
        if user_input is not None:
            return self.async_create_entry(
                data={
                    **self._fallback,
                    CONF_MIN_CONFIDENCE: float(user_input[CONF_MIN_CONFIDENCE]),
                    CONF_ALLOW_WHOLE_HOME: bool(user_input[CONF_ALLOW_WHOLE_HOME]),
                    CONF_DAILY_TOKEN_BUDGET: int(user_input[CONF_DAILY_TOKEN_BUDGET]),
                }
            )
        return self.async_show_form(
            step_id="settings",
            data_schema=_settings_schema(self.config_entry.options),
        )

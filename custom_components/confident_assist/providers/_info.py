"""Typed constructors for ProviderInfo, so each registry keeps its own type."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import probatio as vol
from homeassistant.core import HomeAssistant

from .base import DecisionProvider, FallbackProvider, ProviderInfo

type _Schema = Callable[[HomeAssistant, Mapping[str, Any]], vol.Schema]


def fallback_info(
    key: str,
    schema: _Schema,
    create: Callable[[HomeAssistant, Mapping[str, Any]], Awaitable[FallbackProvider]],
) -> ProviderInfo[FallbackProvider]:
    return ProviderInfo(key, schema, create)


def decision_info(
    key: str,
    schema: _Schema,
    create: Callable[[HomeAssistant, Mapping[str, Any]], Awaitable[DecisionProvider]],
) -> ProviderInfo[DecisionProvider]:
    return ProviderInfo(key, schema, create)

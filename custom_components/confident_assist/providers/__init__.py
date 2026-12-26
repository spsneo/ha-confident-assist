"""Decision and fallback providers.

A provider is one module that declares a ProviderInfo. The config flow and the
agent read the registries below, so a new provider needs no change anywhere else.
"""

from __future__ import annotations

from .base import DecisionProvider, FallbackProvider, ProviderInfo
from .decision.gemini import GEMINI
from .decision.jev import JEV
from .fallback.ha_agent import HA_AGENT

# Decision providers read the sentence and give typed answers with a confidence.
DECISION_PROVIDERS: dict[str, ProviderInfo[DecisionProvider]] = {
    JEV.key: JEV,
    GEMINI.key: GEMINI,
}

# Fallback providers get the whole sentence when the agent does not handle it.
FALLBACK_PROVIDERS: dict[str, ProviderInfo[FallbackProvider]] = {
    HA_AGENT.key: HA_AGENT,
}

__all__ = [
    "DECISION_PROVIDERS",
    "FALLBACK_PROVIDERS",
    "DecisionProvider",
    "FallbackProvider",
    "ProviderInfo",
]

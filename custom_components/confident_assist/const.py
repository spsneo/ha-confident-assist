"""Constants for Confident Assist."""

from typing import Final

DOMAIN: Final = "confident_assist"

# Which provider of each kind an entry uses. Each provider's own settings sit
# beside its key: the decision provider's in the entry's data, because they hold
# the API key, and the fallback provider's in its options.
CONF_DECISION_PROVIDER: Final = "decision_provider"
CONF_FALLBACK_PROVIDER: Final = "fallback_provider"
CONF_FALLBACK_AGENT: Final = "fallback_agent"

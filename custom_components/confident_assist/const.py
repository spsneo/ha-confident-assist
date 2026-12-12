"""Constants for Confident Assist."""

from typing import Final

DOMAIN: Final = "confident_assist"

# Which provider of each kind an entry uses. Each provider's own settings sit
# beside its key: the decision provider's in the entry's data, because they hold
# the API key, and the fallback provider's in its options.
CONF_DECISION_PROVIDER: Final = "decision_provider"
CONF_FALLBACK_PROVIDER: Final = "fallback_provider"
CONF_FALLBACK_AGENT: Final = "fallback_agent"

# How the agent acts. They sit in the entry's options.
CONF_MIN_CONFIDENCE: Final = "min_confidence"
CONF_ALLOW_WHOLE_HOME: Final = "allow_whole_home"
CONF_DAILY_TOKEN_BUDGET: Final = "daily_token_budget"

# Below this, the agent hands the sentence to the fallback rather than guess.
# 0.6 is a starting point, not a calibrated figure: Jev publishes no calibration
# for its confidence, so treat it as an order and measure it on your own words.
DEFAULT_MIN_CONFIDENCE: Final = 0.6

# How many exposed entities one sentence may describe. On Jev, an entity costs
# about 110 input tokens per sentence (190 bytes: once as a reading and once as an
# option), so this cap is about 16,500 tokens. It also stays under the 255 options
# a choice question can hold. A house past it should expose less to Assist.
MAX_ENTITIES: Final = 150

# How many decisions are kept for diagnostics.
TRACE_LENGTH: Final = 20

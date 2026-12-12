# Confident Assist

An Assist agent for Home Assistant that gets things done right, with
confidence. A decision API handles your commands, and an LLM handles the rest.

Each sentence goes to a decision API, which gives typed answers with a
confidence. Clear commands run as Home Assistant intents. Everything else goes,
whole and with nothing done yet, to a fallback agent such as an LLM. Decision
APIs and fallback agents are providers, so new ones are easy to add.

Status: in development. Not ready to install yet.

Requires Home Assistant 2026.11 or newer.

## Development

See [CLAUDE.md](CLAUDE.md) for the rules and the checks to run.

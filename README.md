# Confident Assist

An Assist agent for Home Assistant that gets things done right, with
confidence. A decision API handles your commands, and an LLM handles the rest.

Each sentence goes to a decision API, which gives typed answers with a
confidence. Clear commands run as Home Assistant intents. Everything else goes,
whole and with nothing done yet, to a fallback agent such as an LLM. Decision
APIs and fallback agents are providers, so new ones are easy to add.

## Providers

| Kind | Provider | What it needs |
|---|---|---|
| Decision API | Jev, on TypeSafe, SubQ Snap, OpenRouter or a server of your own | An API key (none for your own server) |
| Fallback | Any Home Assistant conversation agent, such as OpenAI, Anthropic, Google or Ollama | That agent, set up in Home Assistant |

Setup sends one small request to check the API key. It costs a few tokens.

Status: in development. Not ready to install yet.

Requires Home Assistant 2026.11 or newer.

## Development

See [CLAUDE.md](CLAUDE.md) for the rules and the checks to run.

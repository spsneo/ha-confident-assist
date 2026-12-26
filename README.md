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
| Decision API | Jev, on TypeSafe, OpenRouter or a server of your own | An API key (none for your own server) |
| Fallback | Any Home Assistant conversation agent, such as OpenAI, Anthropic, Google or Ollama | That agent, set up in Home Assistant |

Setup sends one small request to check the API key. It costs a few tokens.

## What the agent does

- Runs clear commands as Home Assistant intents: on, off, toggle, brightness,
  and questions about state and temperature. It sees only the entities you
  expose to Assist.
- Answers status questions in short: "Are any lights on in the kids room?"
  gets "Yes, two: shelf and study table." (English only; other languages get
  the full list.)
- Follows up: "turn them off" and "and the living room?" act on the last turn.
- Asks "Do you mean A or B?" when two devices fit the name.
- Never half-acts. When it is not sure, the fallback agent gets the whole
  sentence and nothing has been done.

## Options

| Option | Default | What it does |
|---|---|---|
| Minimum confidence | 0.6 | Below this, the sentence goes to the fallback agent. |
| Allow commands for the whole house | Off | "Turn on all the lights" asks for a room first unless this is on. Turning everything off is always allowed. |
| Daily token budget | 0 (no limit) | Input tokens per day. A sentence that would pass it is not sent. |

Status: in development. Not ready to install yet.

Requires Home Assistant 2026.11 or newer.

## Development

See [CLAUDE.md](CLAUDE.md) for the rules and the checks to run.

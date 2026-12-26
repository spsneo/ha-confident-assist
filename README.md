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

## Install

Requires Home Assistant 2026.11 or newer. Confident Assist is not in the
Marketplace catalog yet, so you add it from its link.

1. Go to **Settings** > **Marketplace**.
2. In the upper-right corner, select **Add from link**.
3. Under **GitHub link**, enter `spsneo/ha-confident-assist`, then select
   **Add**. The first time, the Marketplace asks you to connect GitHub.
4. Open **Confident Assist** in the list and install it.
5. Restart Home Assistant.

## Set up

1. Set up the agent you want as the fallback first, for example OpenAI or
   Ollama. You can skip this; then a sentence the agent does not handle gets
   "Sorry, I did not understand that."
2. Go to **Settings** > **Devices & services** > **Add integration**, and pick
   **Confident Assist**.
3. Pick where Jev runs (TypeSafe, OpenRouter or a server of your own) and
   enter its API key. Setup sends one small request to check it.
4. Pick the fallback agent.
5. Go to **Settings** > **Voice assistants**, open your assistant, and set its
   **Conversation agent** to **Confident Assist**.
6. Expose the devices the agent may control under **Settings** >
   **Voice assistants** > **Expose**. It sees nothing else.

To change the options above, open Confident Assist under **Devices & services**
and select **Configure**.

## Credit

The core logic in `custom_components/confident_assist/core` starts as a copy of
[HA-Jev](https://github.com/AboveColin/HA-Jev) by AboveColin, under the MIT
license. Its copyright line is kept in [LICENSE](LICENSE).

## Development

See [CLAUDE.md](CLAUDE.md) for the rules and the checks to run.

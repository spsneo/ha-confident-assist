# Evaluation set

`commands.yaml` holds spoken commands and what each should lead to: act, answer,
ask, refuse or fall back, and on which rooms, kinds or device. `run.py` sends
each command to a real decision API, saves every answer, and finds the score
limits that give no wrong action and the fewest fallbacks.

A wrong action is worse than a fallback. So limits are picked for no wrong
action first, and only then for fewer fallbacks.

## Run it

It costs money: one billed request per command and run, three runs by default.
The key comes from an environment variable or from `eval/.env`, which git
ignores. Copy `eval/.env.example` to `eval/.env` and fill it in.

```bash
uv venv -p 3.14 .venv && VIRTUAL_ENV=.venv uv pip install -r requirements-dev.txt

GEMINI_API_KEY=... .venv/bin/python eval/run.py --provider gemini
JEV_API_KEY=... .venv/bin/python eval/run.py --provider jev
```

For Jev, `JEV_ENDPOINT` is `typesafe` (the default), `openrouter` or `local`,
with `JEV_URL` and `JEV_MODEL` when needed.

There are two question sets. Set A (the default) is the set on main. Set B asks
one yes/no question per action, room and kind, plus one per likely device, and
code reads the numbers for times and levels. Run both on the same day to compare
them, since the scores shift a little from day to day:

```bash
.venv/bin/python eval/run.py --provider gemini --set B
```

Each run writes `results/<provider>-<set>-<time>.json` with every answer, and a
Markdown report beside it. To score saved answers again after a change to
`core/plan.py`, offline and free:

```bash
.venv/bin/python eval/run.py --report eval/results/gemini-....json
```

A change to the questions themselves needs a new paid run: saved set B answers
are keyed to the questions of the commit that asked them. `--report` scores them
against today's `commands.yaml`.

## Grow it

Add commands from real traces, until the set holds 100 or more. Keep Indian
English, Hindi room words, missing commas and similar names (Master Bedroom and
Master Washroom). Each command lists only the keys it checks.

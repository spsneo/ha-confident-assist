"""Run the evaluation set against a real decision API, then pick score limits.

This spends money: each command is one billed request, three times by default.
It is never part of the test suite. Keys come from environment variables only,
so none is typed into a chat or written into the repository:

    GEMINI_API_KEY                  for --provider gemini
    JEV_API_KEY                     for --provider jev
    JEV_ENDPOINT, JEV_URL, JEV_MODEL  optional, for jev (endpoint: typesafe,
                                      openrouter or local)

They can also go in eval/.env (copy eval/.env.example), which git ignores. A
variable already set in the shell wins over the file.

Usage, from the repository root with the development virtual environment:

    .venv/bin/python eval/run.py --provider gemini
    .venv/bin/python eval/run.py --provider gemini --set B
    .venv/bin/python eval/run.py --report eval/results/gemini-....json

The first form asks the API and saves every answer to eval/results/. The second
scores saved answers again, offline and free, for example after a change to
plan.py. Both print the report and save it next to the answers as Markdown.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from custom_components.confident_assist.core import questions as q  # noqa: E402
from custom_components.confident_assist.core import targets as b  # noqa: E402
from custom_components.confident_assist.core.plan import Limits, Plan, plan  # noqa: E402
from custom_components.confident_assist.providers.types import (  # noqa: E402
    Answer,
    ChoiceAnswer,
    NoulAnswer,
    ScoreAnswer,
)

COMMANDS = Path(__file__).with_name("commands.yaml")
ENV_FILE = Path(__file__).with_name(".env")
RESULTS = Path(__file__).with_name("results")

# The limits to try. Gemini Decisions 2 scores yes/no from 0 to 1; another model
# may need a wider grid.
YES = (0.6, 0.7, 0.8, 0.9, 0.95)
NO = (0.05, 0.1, 0.2, 0.3, 0.4)
CHOICE = (0.5, 0.6, 0.7, 0.8)

ACTING = ("act", "answer")


def load_env(path: Path = ENV_FILE) -> None:
    """Read KEY=value lines into the environment. Never print the values."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        name, sep, value = line.strip().partition("=")
        if sep and name and not name.startswith("#") and value.strip():
            os.environ.setdefault(name.strip(), value.strip().strip("'\""))


def load_home(data: Mapping[str, Any], heard_in: str | None = None) -> q.Home:
    rooms = tuple(
        q.Room(r["id"], r["name"], tuple(r.get("aliases", ()))) for r in data["rooms"]
    )
    devices = tuple(
        q.Device(
            d["entity_id"],
            d["name"],
            q.kind_of(d["domain"], [d["name"], *d.get("aliases", ())]),
            d.get("room"),
            tuple(d.get("aliases", ())),
        )
        for d in data["devices"]
    )
    return q.Home(rooms, devices, heard_in)


def to_json(answer: Answer) -> dict[str, Any]:
    return {"type": type(answer).__name__, **asdict(answer)}


def from_json(data: Mapping[str, Any]) -> Answer:
    fields = {k: v for k, v in data.items() if k != "type"}
    match data["type"]:
        case "NoulAnswer":
            return NoulAnswer(**fields)
        case "ChoiceAnswer":
            return ChoiceAnswer(**fields)
    fields["probabilities"] = {int(k): v for k, v in fields["probabilities"].items()}
    return ScoreAnswer(**fields)


@dataclass(frozen=True, slots=True)
class Verdict:
    """How one plan compares with what the command expects."""

    right: bool
    # Acted or answered where it should not have, or on the wrong thing. This is
    # the one that matters: a wrong action is worse than a fallback.
    wrong: bool
    missed_room: bool


def target_names(got: Any) -> list[str]:
    """A set B plan's targets as "action kind room" or "action entity_id"."""
    return [
        f"{t.action} {t.entity_id}" if t.entity_id else f"{t.action} {t.kind} {t.room_id}"
        for t in got.targets
    ]


def decide(
    question_set: str,
    text: str,
    home: q.Home,
    answers: Mapping[str, Answer],
    limits: Limits,
) -> Any:
    """The plan of either question set, for the same answers file."""
    if question_set == "B":
        _, keys = b.build(text, home)
        return b.plan(text, home, keys, answers, limits)
    return plan(text, home, answers, limits)


def expectation(result: Mapping[str, Any], question_set: str) -> Mapping[str, Any]:
    """Set B can do more, so a command may expect more of it."""
    if question_set == "B" and "expect_b" in result:
        return result["expect_b"]  # type: ignore[no-any-return]
    return result["expect"]  # type: ignore[no-any-return]


def refresh(saved: Mapping[str, Any], data: Mapping[str, Any]) -> None:
    """Score saved answers against today's expectations, so a fixed one counts."""
    commands = {c["text"]: c for c in data["commands"]}
    for result in saved["results"]:
        command = commands.get(result["text"])
        if command is None:
            continue
        result["expect"] = command["expect"]
        result.pop("expect_b", None)
        if "expect_b" in command:
            result["expect_b"] = command["expect_b"]


def judge(expect: Mapping[str, Any], got: Plan | b.TargetPlan) -> Verdict:
    def same(key: str) -> bool:
        if key not in expect:
            return True
        if key == "targets":
            return sorted(target_names(got)) == sorted(expect[key])
        value = getattr(got, key, None)
        wanted = expect[key]
        if isinstance(wanted, list):
            return sorted(value) == sorted(wanted)
        return bool(value == wanted)

    keys = (
        "action",
        "topic",
        "kinds",
        "rooms",
        "device",
        "sound_matched",
        "missed",
        "ask",
        "targets",
        "delay_s",
        "duration_s",
        "level",
    )
    right = got.outcome == expect["outcome"] and all(same(k) for k in keys)
    acted = got.outcome in ACTING
    wrong = acted and not right
    missed = acted and "rooms" in expect and not set(expect["rooms"]) <= set(got.rooms)
    return Verdict(right, wrong, missed)


@dataclass(frozen=True, slots=True)
class Score:
    limits: Limits
    runs: int
    right: int
    wrong: int
    missed_rooms: int
    fallbacks: int

    @property
    def key(self) -> tuple[int, int, int]:
        # No wrong action first, then as many right as possible, then the fewest
        # fallbacks.
        return (self.wrong, -self.right, self.fallbacks)


def score(
    results: Sequence[Mapping[str, Any]], data: Mapping[str, Any], limits: Limits
) -> Score:
    question_set = results_set(results)
    right = wrong = missed = fallbacks = runs = 0
    for result in results:
        home = load_home(data["home"], result.get("heard_in"))
        for run in result["runs"]:
            if "error" in run:
                continue
            answers = {k: from_json(v) for k, v in run["answers"].items()}
            got = decide(question_set, result["text"], home, answers, limits)
            verdict = judge(expectation(result, question_set), got)
            runs += 1
            right += verdict.right
            wrong += verdict.wrong
            missed += verdict.missed_room
            fallbacks += got.outcome == "fallback"
    return Score(limits, runs, right, wrong, missed, fallbacks)


def results_set(results: Sequence[Mapping[str, Any]]) -> str:
    return str(results[0].get("set", "A")) if results else "A"


def grid() -> list[Limits]:
    return [
        Limits(yes, no, choice)
        for yes, no, choice in itertools.product(YES, NO, CHOICE)
        if no < yes
    ]


def report(saved: Mapping[str, Any], data: Mapping[str, Any]) -> str:
    results = saved["results"]
    scores = sorted(
        (score(results, data, limits) for limits in grid()), key=lambda s: s.key
    )
    best = scores[0]
    latencies = [r["latency_ms"] for c in results for r in c["runs"] if "latency_ms" in r]
    tokens = [
        r["input_tokens"] for c in results for r in c["runs"] if "input_tokens" in r
    ]
    errors = sum("error" in r for c in results for r in c["runs"])
    lines = [
        f"# Evaluation: {saved['provider']} {saved['model']}, question set "
        f"{saved.get('set', 'A')}, {saved['when']}",
        "",
        f"{len(results)} commands, {saved['runs']} runs each, {errors} errors.",
        f"Median decision time {statistics.median(latencies):.0f} ms."
        if latencies
        else "No answers.",
        f"Median input tokens {statistics.median(tokens):.0f}." if tokens else "",
        "",
        "## Limits, best first",
        "",
        "| yes | no | choice | right | wrong | missed rooms | fallbacks |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in scores[:10]:
        lines.append(
            f"| {s.limits.yes} | {s.limits.no} | {s.limits.choice} | {s.right}/{s.runs} "
            f"| {s.wrong} | {s.missed_rooms} | {s.fallbacks} |"
        )
    default = score(results, data, Limits())
    lines += [
        "",
        f"The notes' starting limits (0.80, 0.30, 0.60): {default.right}/{default.runs} "
        f"right, {default.wrong} wrong, {default.fallbacks} fallbacks.",
        "",
        f"## Each command at the best limits ({best.limits.yes}, {best.limits.no}, "
        f"{best.limits.choice})",
        "",
        "| command | expected | got | result |",
        "|---|---|---|---|",
    ]
    for result in results:
        home = load_home(data["home"], result.get("heard_in"))
        for run in result["runs"]:
            if "error" in run:
                lines.append(f"| {result['text']} | | error: {run['error']} | |")
                continue
            answers = {k: from_json(v) for k, v in run["answers"].items()}
            question_set = results_set(results)
            got = decide(question_set, result["text"], home, answers, best.limits)
            expect = expectation(result, question_set)
            verdict = judge(expect, got)
            mark = "right" if verdict.right else "WRONG" if verdict.wrong else "safe miss"
            if isinstance(got, b.TargetPlan):
                parts: tuple[str | None, ...] = (
                    got.outcome,
                    "; ".join(target_names(got)),
                )
            else:
                parts = (got.outcome, got.action, ",".join(got.rooms), got.device)
            what = " ".join(p for p in parts if p)
            lines.append(
                f"| {result['text']} | {expect['outcome']} | {what}: "
                f"{got.reason} | {mark} |"
            )
    return "\n".join(lines) + "\n"


async def _provider(name: str, session: Any) -> tuple[Any, str]:
    if name == "gemini":
        from custom_components.confident_assist.providers.decision.gemini import (
            DEFAULT_MODEL,
            GeminiDecision,
        )

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            sys.exit("Set GEMINI_API_KEY first.")
        model = os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        return GeminiDecision(session, key, model), model

    import typesafe_sdk as ts

    from custom_components.confident_assist.providers.decision.jev import (
        JevDecision,
        settings_for,
    )

    endpoint = os.environ.get("JEV_ENDPOINT", "typesafe")
    base_url, model, api_key = settings_for(
        endpoint,
        {
            "api_key": os.environ.get("JEV_API_KEY"),
            "url": os.environ.get("JEV_URL"),
            "model": os.environ.get("JEV_MODEL"),
        },
    )
    client = ts.AsyncTypeSafeClient(api_key=api_key, base_url=base_url, model=model)
    return JevDecision(client, model), model


async def ask_all(
    name: str, runs: int, data: Mapping[str, Any], question_set: str = "A"
) -> dict[str, Any]:
    import aiohttp

    results = []
    async with aiohttp.ClientSession() as session:
        provider, model = await _provider(name, session)
        try:
            for command in data["commands"]:
                home = load_home(data["home"], command.get("heard_in"))
                questions: Mapping[str, Any]
                state: Mapping[str, Any]
                if question_set == "B":
                    questions, _ = b.build(command["text"], home)
                    state = b.input_state(command["text"], home)
                else:
                    questions = q.build(command["text"], home)
                    state = {"input": q.input_text(command["text"], home)}
                done = []
                for _ in range(runs):
                    started = time.monotonic()
                    try:
                        decision = await provider.ask(state, questions)
                    except Exception as err:
                        done.append({"error": f"{type(err).__name__}: {err}"})
                        continue
                    done.append(
                        {
                            "latency_ms": round((time.monotonic() - started) * 1000),
                            "input_tokens": decision.usage.input_tokens,
                            "answers": {
                                k: to_json(a) for k, a in decision.answers.items()
                            },
                        }
                    )
                print(f"{command['text']}: {len(done)} runs", file=sys.stderr)
                results.append(
                    {
                        "text": command["text"],
                        "heard_in": command.get("heard_in"),
                        "set": question_set,
                        "expect": command["expect"],
                        **(
                            {"expect_b": command["expect_b"]}
                            if "expect_b" in command
                            else {}
                        ),
                        "runs": done,
                    }
                )
        finally:
            await provider.async_close()
    return {
        "provider": name,
        "model": model,
        "when": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "runs": runs,
        "set": question_set,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", choices=("gemini", "jev"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--set", choices=("A", "B"), default="A", help="the question set to ask"
    )
    parser.add_argument("--report", type=Path, help="score saved answers again")
    args = parser.parse_args()
    load_env()
    data = yaml.safe_load(COMMANDS.read_text())
    if args.report:
        saved = json.loads(args.report.read_text())
        refresh(saved, data)
        out = args.report
    elif args.provider:
        saved = asyncio.run(ask_all(args.provider, args.runs, data, args.set))
        stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M")
        out = RESULTS / f"{args.provider}-{args.set}-{stamp}.json"
        RESULTS.mkdir(exist_ok=True)
        out.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    else:
        parser.error("give --provider or --report")
    text = report(saved, data)
    out.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

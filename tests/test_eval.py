"""The evaluation set and its runner, offline: no request is sent."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from custom_components.confident_assist.core import questions as q
from custom_components.confident_assist.providers.types import (
    ChoiceAnswer,
    Decision,
    NoulAnswer,
    ScoreAnswer,
    Usage,
)

EVAL = Path(__file__).resolve().parent.parent / "eval"
_spec = importlib.util.spec_from_file_location("eval_run", EVAL / "run.py")
assert _spec and _spec.loader
run = importlib.util.module_from_spec(_spec)
sys.modules["eval_run"] = run
_spec.loader.exec_module(run)

DATA = yaml.safe_load((EVAL / "commands.yaml").read_text())


def test_every_expected_room_and_device_is_in_the_home() -> None:
    home = run.load_home(DATA["home"])
    rooms = {r.id for r in home.rooms}
    devices = {d.entity_id for d in home.devices}
    outcomes = {"act", "answer", "ask", "refuse", "fallback"}
    assert len(DATA["commands"]) >= 30
    for command in DATA["commands"]:
        expect = command["expect"]
        assert expect["outcome"] in outcomes, command["text"]
        assert set(expect.get("rooms", [])) <= rooms, command["text"]
        assert set(expect.get("sound_matched", [])) <= rooms, command["text"]
        assert expect.get("device", "light.deck") in devices, command["text"]
        assert command.get("heard_in", "deck") in rooms, command["text"]
    assert any(d.kind == "air_purifier" for d in home.devices)


def test_answers_survive_the_results_file() -> None:
    for answer in (
        NoulAnswer(0.2),
        ChoiceAnswer("a", 0.7, {"a": 0.7, "b": 0.3}),
        ScoreAnswer(1.5, 0.6, {0: 0.1, 1: 0.3, 2: 0.6}),
    ):
        assert run.from_json(run.to_json(answer)) == answer


class _Fake:
    """Finds the three rooms of the manfire commands and says no to everything else."""

    def __init__(self) -> None:
        self.asked: list[dict[str, Any]] = []

    async def ask(self, state: Any, questions: Any) -> Decision:
        self.asked.append(dict(state))
        found: dict[str, Any] = {k: NoulAnswer(0.01) for k in questions}
        found["topic"] = ChoiceAnswer("device", 0.97)
        action = "turn_on" if "Turn on" in state.get("input", "") else "turn_off"
        found["action"] = ChoiceAnswer(action, 0.97)
        if "manfire" in state.get("input", ""):
            found |= {
                "room_master_bedroom": NoulAnswer(0.997),
                "room_study_room": NoulAnswer(0.996),
                "room_mandir": NoulAnswer(0.984),
                "kind_light": NoulAnswer(0.99),
            }
        if "device" in questions:
            found["device"] = ChoiceAnswer(q.OTHER, 0.9)
        return Decision(found, Usage(500, 0), "fake")

    async def async_close(self) -> None:
        return


async def test_a_run_saves_every_answer_and_the_report_scores_it() -> None:
    fake = _Fake()
    small = DATA | {"commands": DATA["commands"][:4]}

    async def provider(name: str, session: Any) -> tuple[_Fake, str]:
        return fake, "fake-model"

    with patch.object(run, "_provider", provider):
        saved = await run.ask_all("gemini", 2, small)

    assert len(fake.asked) == 8
    # The input is the plain text of section 6, with no device state.
    assert "Rooms in this home:" in fake.asked[0]["input"]
    assert "off" not in fake.asked[0]["input"].split("Command:")[0]
    first = saved["results"][0]
    assert first["runs"][0]["input_tokens"] == 500

    text = run.report(saved, small)
    assert "starting limits (0.80, 0.30, 0.60): 4/8 right, 0 wrong" in text
    assert "manfire | act | act turn_off master_bedroom,study_room,mandir" in text
    # Turning lights on with a guessed room never acts, whatever the limits.
    best = sorted(
        (run.score(saved["results"], small, limits) for limits in run.grid()),
        key=lambda s: s.key,
    )[0]
    assert best.wrong == 0


def test_a_failed_request_is_kept_as_an_error() -> None:
    saved = {
        "provider": "gemini",
        "model": "m",
        "when": "now",
        "runs": 1,
        "results": [
            {"text": "x", "expect": {"outcome": "fallback"}, "runs": [{"error": "boom"}]}
        ],
    }
    text = run.report(saved, DATA)
    assert "1 errors" in text
    assert "error: boom" in text


def test_every_set_b_expectation_names_real_targets() -> None:
    home = run.load_home(DATA["home"])
    rooms = {r.id for r in home.rooms}
    devices = {d.entity_id for d in home.devices}
    for command in DATA["commands"]:
        expect = command.get("expect_b")
        if expect is None:
            continue
        assert set(expect.get("rooms", [])) <= rooms, command["text"]
        for target in expect.get("targets", []):
            action, *rest = target.split()
            assert action in ("turn_on", "turn_off", "check"), target
            assert rest[-1] in rooms | devices, target


async def test_set_b_runs_and_reports_with_its_own_expectations() -> None:
    fake = _Fake()
    small = DATA | {"commands": [c for c in DATA["commands"] if "expect_b" in c][:2]}

    async def provider(name: str, session: Any) -> tuple[_Fake, str]:
        return fake, "fake-model"

    with patch.object(run, "_provider", provider):
        saved = await run.ask_all("jev", 1, small, "B")

    # Set B sends the input as one object that its questions point at.
    assert fake.asked[0]["command"] == small["commands"][0]["text"]
    assert saved["set"] == "B"
    text = run.report(saved, small)
    assert "question set B" in text
    # The fake gives no set B answers, so each command is a safe miss.
    assert "| act | fallback" in text


def test_keys_can_come_from_a_file_but_the_shell_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# note\nGEMINI_API_KEY='abc'\nJEV_API_KEY=\nJEV_MODEL=shell\nnothing\n"
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("JEV_API_KEY", raising=False)
    monkeypatch.setenv("JEV_MODEL", "mine")
    run.load_env(env)
    run.load_env(tmp_path / "missing")
    assert os.environ["GEMINI_API_KEY"] == "abc"
    assert "JEV_API_KEY" not in os.environ
    assert os.environ["JEV_MODEL"] == "mine"


def test_saved_answers_are_scored_against_todays_expectations() -> None:
    text = DATA["commands"][0]["text"]
    saved = {
        "results": [
            {"text": text, "expect": {"outcome": "old"}, "expect_b": {"outcome": "old"}},
            {"text": "a command no longer in the set", "expect": {"outcome": "old"}},
        ]
    }
    run.refresh(saved, DATA)
    assert saved["results"][0]["expect"] == DATA["commands"][0]["expect"]
    assert saved["results"][0].get("expect_b") == DATA["commands"][0].get("expect_b")
    assert saved["results"][1]["expect"] == {"outcome": "old"}

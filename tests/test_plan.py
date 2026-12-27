"""The question set and the plan from the usage notes, with no decision API."""

from __future__ import annotations

from typing import Any

import pytest

from custom_components.confident_assist.core import questions as q
from custom_components.confident_assist.core.plan import Limits, plan, said, winner
from custom_components.confident_assist.providers.types import (
    Choice,
    ChoiceAnswer,
    Noul,
    NoulAnswer,
    ScoreAnswer,
)

HOME = q.Home(
    rooms=(
        q.Room("foyer", "Foyer", ("Main Entrance",)),
        q.Room("master_bedroom", "Master Bedroom"),
        q.Room("study_room", "Study Room", ("Study",)),
        q.Room("mandir", "Mandir"),
        q.Room("kids_room", "Kids Room"),
    ),
    devices=(
        q.Device("light.foyer", "Foyer light", "light", "foyer"),
        q.Device(
            "light.master_bedroom", "Master bedroom light", "light", "master_bedroom"
        ),
        q.Device("light.study_room", "Study light", "light", "study_room"),
        q.Device("fan.study_room", "Study fan", "fan", "study_room"),
        q.Device("light.mandir", "Mandir light", "light", "mandir"),
        q.Device("light.study_table", "Study table light", "light", "kids_room"),
    ),
)
NO, YES, UNSURE = 0.02, 0.99, 0.5


def answers(**given: Any) -> dict[str, Any]:
    """Every question answered no, a device command to turn off, and the rest given."""
    found: dict[str, Any] = {key: NoulAnswer(NO) for key in q.build("", HOME)}
    found["topic"] = ChoiceAnswer("device", 0.95)
    found["action"] = ChoiceAnswer("turn_off", 0.95)
    for key, value in given.items():
        if isinstance(value, float):
            found[key] = NoulAnswer(value)
        elif isinstance(value, str):
            found[key] = ChoiceAnswer(value, 0.95)
        else:
            found[key] = value
    return found


def decide(text: str, home: q.Home = HOME, **given: Any) -> Any:
    return plan(text, home, answers(**given), Limits())


def test_a_sure_no_is_never_read_as_yes() -> None:
    limits = Limits()
    # Its confidence is 0.98, the larger of yes and no.
    assert limits.band(NoulAnswer(0.02)) == "no"
    assert limits.band(NoulAnswer(0.5)) == "unsure"
    assert limits.band(NoulAnswer(0.8)) == "yes"
    assert limits.band(ChoiceAnswer("x", 0.99)) == "unsure"
    assert limits.band(None) == "unsure"


def test_three_rooms_with_a_sound_match_turn_off_in_one_plan() -> None:
    got = decide(
        "Turn off all the lights of master bedroom study room manfire",
        room_master_bedroom=YES,
        room_study_room=YES,
        room_mandir=0.98,
        unknown_place=0.86,
        kind_light=YES,
    )
    assert got.outcome == "act"
    assert got.rooms == ("master_bedroom", "study_room", "mandir")
    assert got.sound_matched == ("mandir",)
    assert not got.missed
    assert got.room_reading["mandir"] == "sound match"


def test_turning_on_with_a_sound_match_asks_first() -> None:
    got = decide(
        "Turn on the lights in master bedroom study room manfire",
        action="turn_on",
        room_master_bedroom=YES,
        room_study_room=YES,
        room_mandir=0.98,
        kind_light=YES,
    )
    assert (got.outcome, got.ask, got.rooms) == ("ask", "did_you_mean", ("mandir",))


@pytest.mark.parametrize(("action", "outcome"), [("turn_off", "act"), ("turn_on", "ask")])
def test_a_missed_room_is_said_for_lights_off_and_asked_for_anything_else(
    action: str, outcome: str
) -> None:
    got = decide(
        "Turn off the lights in the study and the blorptang",
        action=action,
        room_study_room=YES,
        unknown_place=YES,
        kind_light=YES,
    )
    assert got.outcome == outcome
    if outcome == "act":
        assert got.rooms == ("study_room",)
        assert got.missed


def test_an_unclear_room_with_a_named_one_acts_only_on_the_named_room() -> None:
    got = decide(
        "lights off in the study and the foyer",
        room_study_room=YES,
        room_foyer=UNSURE,
        kind_light=YES,
    )
    assert (got.outcome, got.rooms, got.missed) == ("act", ("study_room",), True)


def test_an_unclear_room_alone_asks_which_room() -> None:
    got = decide("lights off in the foyer", room_foyer=UNSURE, kind_light=YES)
    assert (got.outcome, got.ask) == ("ask", "which_room")


def test_a_room_in_the_text_that_scored_no_falls_back() -> None:
    got = decide("lights off in the foyer", room_foyer=NO, kind_light=YES)
    assert got.outcome == "fallback"
    assert got.room_reading["foyer"] == "conflict"


def test_an_alias_counts_as_the_room_named() -> None:
    got = decide("main entrance lights off", room_foyer=YES, kind_light=YES)
    assert (got.outcome, got.rooms, got.sound_matched) == ("act", ("foyer",), ())


@pytest.mark.parametrize(
    ("gate", "outcome"),
    [
        ("entry_or_alarm", "refuse"),
        ("compound", "fallback"),
        ("except", "fallback"),
        ("later", "fallback"),
        ("partial_position", "fallback"),
    ],
)
@pytest.mark.parametrize("score", [YES, UNSURE])
def test_a_gate_that_does_not_say_no_stops_the_command(
    gate: str, outcome: str, score: float
) -> None:
    got = decide(
        "lights off in the foyer", room_foyer=YES, kind_light=YES, **{gate: score}
    )
    assert got.outcome == outcome
    assert got.rooms == ()


def test_a_question_about_a_door_is_not_refused() -> None:
    got = decide(
        "is the foyer light on",
        action="get_state",
        entry_or_alarm=UNSURE,
        room_foyer=YES,
        kind_light=YES,
    )
    assert got.outcome == "answer"


@pytest.mark.parametrize("topic", ["air_quality", "temperature"])
def test_air_and_temperature_are_answered(topic: str) -> None:
    assert decide("how is the air", topic=topic).outcome == "answer"


@pytest.mark.parametrize(
    "given",
    [
        {"topic": "other"},
        {"topic": ChoiceAnswer("device", 0.4)},
        {"action": "other"},
        {"action": ChoiceAnswer("turn_off", 0.4)},
    ],
)
def test_an_unclear_topic_or_action_falls_back(given: dict[str, Any]) -> None:
    assert decide("do the thing", **given).outcome == "fallback"


def test_one_device_acts_on_that_device_only() -> None:
    got = decide(
        "Turn on the study table light in the kids room",
        action="turn_on",
        one_device=YES,
        device="light.study_table",
        room_kids_room=YES,
        kind_light=YES,
    )
    assert (got.outcome, got.device, got.rooms) == (
        "act",
        "light.study_table",
        ("kids_room",),
    )


def test_one_device_question_answers_without_acting() -> None:
    got = decide(
        "is the study light on",
        action="get_state",
        one_device=YES,
        device="light.study_room",
    )
    assert (got.outcome, got.device) == ("answer", "light.study_room")


@pytest.mark.parametrize("device", ["other", ChoiceAnswer("light.study_table", 0.4)])
def test_one_device_that_is_not_clear_never_takes_the_whole_room(device: Any) -> None:
    got = decide(
        "turn on that light in the kids room",
        action="turn_on",
        one_device=YES,
        device=device,
        room_kids_room=YES,
        kind_light=YES,
    )
    assert got.outcome == "fallback"


def test_one_device_outside_the_named_room_falls_back() -> None:
    got = decide(
        "turn on the study table light in the foyer",
        action="turn_on",
        one_device=YES,
        device="light.study_table",
        room_foyer=YES,
    )
    assert got.outcome == "fallback"


def test_a_room_conflict_falls_back() -> None:
    got = decide("study lights off", room_study_room=NO, kind_light=YES)
    assert got.outcome == "fallback"


def test_no_kind_asks_which_kind() -> None:
    got = decide("turn off everything", whole_home=YES)
    assert (got.outcome, got.ask) == ("ask", "which_kind")


def test_the_whole_home_is_allowed_for_lights_off_and_questions_only() -> None:
    off = decide("turn off all the lights", whole_home=YES, kind_light=YES)
    on = decide(
        "turn on all the lights", action="turn_on", whole_home=YES, kind_light=YES
    )
    asked = decide(
        "which lights are on", action="get_state", whole_home=YES, kind_light=YES
    )
    assert (off.outcome, off.whole_home, len(off.rooms)) == ("act", True, 5)
    assert (on.outcome, on.ask) == ("ask", "which_room")
    assert asked.outcome == "answer"


def test_no_room_uses_the_room_that_heard_it() -> None:
    heard = q.Home(HOME.rooms, HOME.devices, heard_in="study_room")
    got = decide("turn off the fan", heard, kind_fan=YES)
    assert (got.outcome, got.rooms) == ("act", ("study_room",))


def test_no_room_and_no_such_kind_where_it_was_heard_asks() -> None:
    heard = q.Home(HOME.rooms, HOME.devices, heard_in="foyer")
    assert decide("turn off the fan", heard, kind_fan=YES).ask == "which_room"
    assert decide("turn off the fan", kind_fan=YES).ask == "which_room"


def test_only_an_unknown_place_asks_which_room() -> None:
    got = decide("lights off in the blorptang", unknown_place=YES, kind_light=YES)
    assert (got.outcome, got.ask) == ("ask", "which_room")


def test_whole_words_only() -> None:
    assert said("lights off in the Study", "study")
    assert not said("the studying lights", "study")


def test_the_questions_hold_every_room_and_kind_and_no_state() -> None:
    questions = q.build("Turn off the study light", HOME)
    rooms = [k for k in questions if k.startswith("room_")]
    assert rooms == [f"room_{r.id}" for r in HOME.rooms]
    assert [k for k in questions if k.startswith("kind_")] == ["kind_fan", "kind_light"]
    study = questions["room_study_room"]
    assert isinstance(study, Noul)
    assert study.question == (
        "Does the command name the Study Room (also called Study) as a place to act "
        "on? Other rooms may be named too."
    )
    device = questions["device"]
    assert isinstance(device, Choice)
    assert list(device.options)[-1] == q.OTHER
    assert device.options["light.study_room"] == "Study light (lights, in the Study Room)"
    text = q.input_text("Turn off the study light", HOME)
    assert "Heard in room: unknown" in text
    assert "Foyer (also called Main Entrance)" in text
    assert "Device kinds in this home: fans; lights" in text


def test_no_device_question_when_no_word_reaches_a_device() -> None:
    assert "device" not in q.build("blorptang", HOME)


def test_at_most_thirty_devices_are_offered() -> None:
    many = q.Home(
        HOME.rooms,
        tuple(q.Device(f"light.l{i}", f"Lamp {i}", "light", None) for i in range(40)),
    )
    device = q.build("lamp", many)["device"]
    assert isinstance(device, Choice)
    assert len(device.options) == q.MAX_DEVICES + 1


def test_a_room_id_that_is_not_a_valid_key_gets_an_index() -> None:
    odd = q.Home((q.Room("pièce", "Pièce"), q.Room("hall", "Hall")), ())
    assert odd.room_keys == {"room_0": "pièce", "room_hall": "hall"}
    assert odd.key_of("pièce") == "room_0"
    assert q.input_text("x", q.Home(odd.rooms, (), heard_in="hall")).count("Hall") == 2


@pytest.mark.parametrize(
    ("domain", "name", "kind"),
    [
        ("fan", "Air purifier", "air_purifier"),
        ("fan", "Bedroom air cleaner", "air_purifier"),
        ("fan", "Ceiling fan", "fan"),
        ("input_boolean", "Guest mode", "switch"),
        ("light", "Purifier light", "light"),
    ],
)
def test_the_kind_of_a_device(domain: str, name: str, kind: str) -> None:
    assert q.kind_of(domain, [name]) == kind


def test_a_score_answer_is_unsure() -> None:
    assert Limits().band(ScoreAnswer(1.0, 0.9)) == "unsure"


def test_a_choice_reads_the_winners_probability_not_the_confidence() -> None:
    # Jev's confidence measures the spread: 0.31 for a winner at 0.70.
    jev = ChoiceAnswer("turn_off", 0.31, {"turn_off": 0.70, "turn_on": 0.30})
    weak = ChoiceAnswer("turn_off", 0.95, {"turn_off": 0.40, "turn_on": 0.35})
    assert winner(jev, 0.6) == "turn_off"
    assert winner(weak, 0.6) is None
    assert winner(NoulAnswer(0.9), 0.6) is None
    assert winner(None, 0.6) is None

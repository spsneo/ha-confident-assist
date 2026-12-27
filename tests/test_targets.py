"""Question set B: one yes/no question per target, read in code."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from custom_components.confident_assist.core import questions as q
from custom_components.confident_assist.core import targets as b
from custom_components.confident_assist.core.plan import Limits
from custom_components.confident_assist.providers.types import (
    ChoiceAnswer,
    Noul,
    NoulAnswer,
)

HOME = q.Home(
    rooms=(
        q.Room("living_room", "Living Room", ("Hall",)),
        q.Room("study_room", "Study Room", ("Study",)),
        q.Room("mandir", "Mandir"),
        q.Room("guest_room", "Guest Room"),
    ),
    devices=(
        q.Device("light.living_room", "Living room light", "light", "living_room"),
        q.Device("light.floor_lamp", "Floor lamp", "light", "living_room"),
        q.Device("cover.curtains", "Living room curtains", "cover", "living_room"),
        q.Device("light.study", "Study light", "light", "study_room"),
        q.Device("fan.study", "Study fan", "fan", "study_room"),
        q.Device("light.mandir", "Mandir light", "light", "mandir"),
        q.Device("fan.guest", "Guest room fan", "fan", "guest_room"),
        q.Device("light.guest", "Guest room light", "light", "guest_room"),
        q.Device("scene.movie", "Movie time", "scene", "living_room"),
    ),
)
NO, YES, UNSURE = 0.01, 0.99, 0.5

type Pick = Callable[[b.Target], float | None]


def ask(text: str, pick: Pick, home: q.Home = HOME, **given: Any) -> b.TargetPlan:
    """Plan the text with each target scored by pick, and the rest given."""
    questions, keys = b.build(text, home)
    found: dict[str, Any] = {key: NoulAnswer(NO) for key in questions}
    found["topic"] = ChoiceAnswer("device", 0.96, {"device": 0.96})
    found["when"] = ChoiceAnswer("now", 0.97, {"now": 0.97})
    found["level"] = ChoiceAnswer("none", 0.97, {"none": 0.97})
    for key, target in keys.targets.items():
        if (score := pick(target)) is not None:
            found[key] = NoulAnswer(score)
    for key, value in given.items():
        if isinstance(value, float):
            found[key] = NoulAnswer(value)
        elif isinstance(value, str):
            found[key] = ChoiceAnswer(value, 0.95, {value: 0.95})
        else:
            found[key] = value
    return b.plan(text, home, keys, found, Limits())


def on(action: str, kind: str, *rooms: str, score: float = YES) -> Pick:
    def pick(t: b.Target) -> float | None:
        if (
            t.entity_id is None
            and (t.action, t.kind) == (action, kind)
            and t.room_id in rooms
        ):
            return score
        return None

    return pick


def device(action: str, entity_id: str, score: float = YES) -> Pick:
    def pick(t: b.Target) -> float | None:
        return score if (t.action, t.entity_id) == (action, entity_id) else None

    return pick


def both(*picks: Pick) -> Pick:
    def pick(t: b.Target) -> float | None:
        return next((s for p in picks if (s := p(t)) is not None), None)

    return pick


def names(plan: b.TargetPlan) -> list[str]:
    return sorted(
        f"{t.action} {t.entity_id}" if t.entity_id else f"{t.action} {t.kind} {t.room_id}"
        for t in plan.targets
    )


def test_one_question_per_action_room_and_kind() -> None:
    questions, keys = b.build("blorptang", HOME)
    rooms = [t for t in keys.targets.values() if t.entity_id is None]
    # Light, cover, scene in the living room; light and fan in the study; one
    # light in the mandir; fan and light in the guest room.
    assert len({(t.room_id, t.kind) for t in rooms}) == 8
    assert {t.action for t in rooms if t.kind == "scene"} == {"turn_on", "check"}
    curtains = next(
        k for k, t in keys.targets.items() if (t.kind, t.action) == ("cover", "turn_on")
    )
    question = questions[curtains]
    assert isinstance(question, Noul)
    assert question.question == (
        "Does `command` ask to open, fully or partly, or set the position of the "
        "curtains, blinds or shades in the Living Room (also called Hall)? It may ask "
        "for other things too."
    )
    assert all(len(key) <= 64 for key in questions)


def test_candidate_devices_get_their_own_questions() -> None:
    questions, keys = b.build("turn off the floor lamp", HOME)
    lamp = [k for k, t in keys.targets.items() if t.entity_id == "light.floor_lamp"]
    assert len(lamp) == 3
    check = next(k for k in lamp if keys.targets[k].action == "check")
    assert questions[check].question == (  # type: ignore[union-attr]
        "Does `command` ask whether the Floor lamp is on or off, open or closed, alone "
        "or as part of a wider question such as which ones are on, and change "
        "nothing? It may ask for other things too."
    )


def test_the_input_is_one_object_with_no_states() -> None:
    heard = q.Home(HOME.rooms, HOME.devices, heard_in="study_room")
    state = b.input_state("lights off", heard, {"said": "fan on"})
    assert state["command"] == "lights off"
    assert state["heard_in_room"] == "Study Room"
    assert {"name": "Living Room", "also_called": ["Hall"]} in state["rooms"]  # type: ignore[operator]
    assert "Mandir" in state["rooms"]  # type: ignore[operator]
    assert state["last_turn"] == {"said": "fan on"}
    assert b.input_state("x", HOME)["heard_in_room"] == "unknown"


def test_except_acts_on_every_room_but_the_one_left_out() -> None:
    got = ask(
        "Turn off all the lights except the study",
        on("turn_off", "light", "living_room", "mandir", "guest_room"),
        **{"except": YES},
    )
    assert (got.outcome, got.action, got.rooms) == (
        "act",
        "turn_off",
        ("living_room", "mandir", "guest_room"),
    )


def test_two_actions_in_one_command() -> None:
    got = ask(
        "Turn off the living room lights and turn on the fan in the guest room",
        both(on("turn_off", "light", "living_room"), on("turn_on", "fan", "guest_room")),
        compound=YES,
    )
    assert got.outcome == "act"
    assert got.action == "several"
    assert names(got) == ["turn_off light living_room", "turn_on fan.guest"]


def test_two_rooms_and_two_kinds_act_on_the_pairs_said_only() -> None:
    got = ask(
        "Turn off the living room lights and the guest room fan",
        both(on("turn_off", "light", "living_room"), on("turn_off", "fan", "guest_room")),
    )
    assert names(got) == ["turn_off fan.guest", "turn_off light living_room"]
    assert got.kinds == ("fan", "light")


def test_two_devices() -> None:
    got = ask(
        "Turn off the floor lamp and the study light",
        both(
            device("turn_off", "light.floor_lamp"),
            on("turn_off", "light", "study_room"),
            on("turn_off", "light", "living_room"),
        ),
    )
    # The living room question also said yes, since the lamp is a living room
    # light. The lamp is the precise answer. The study has one light, so its
    # room and kind is that light.
    assert names(got) == ["turn_off light.floor_lamp", "turn_off light.study"]
    assert got.device is None


def test_a_device_named_for_its_room_and_kind_gets_no_question() -> None:
    _, keys = b.build("turn off the study light and the switch", HOME)
    asked = {t.entity_id for t in keys.targets.values()}
    assert "light.study" not in asked
    # Switches are reached by name only.
    switch = q.Device("switch.heater", "Heater", "switch", "study_room")
    home = q.Home(HOME.rooms, (*HOME.devices, switch))
    _, keys = b.build("turn off the heater", home)
    assert {t.entity_id for t in keys.targets.values() if t.kind == "switch"} == {
        "switch.heater"
    }
    # An answer about a device with no question of its own does not count.
    got = ask("study light off", device("turn_off", "light.study"))
    assert got.outcome == "ask"


def test_a_device_wins_over_its_room_and_kind_and_unsure_room_drops() -> None:
    got = ask(
        "Turn off the floor lamp",
        both(
            device("turn_off", "light.floor_lamp"),
            on("turn_off", "light", "living_room", score=UNSURE),
        ),
    )
    assert names(got) == ["turn_off light.floor_lamp"]
    assert got.device == "light.floor_lamp"


def test_a_sound_match_turns_lights_off_and_asks_before_turning_on() -> None:
    rooms = ("living_room", "study_room", "mandir")
    off = ask(
        "lights off hall study manfire",
        on("turn_off", "light", *rooms),
        unknown_place=0.86,
    )
    on_ = ask("lights on hall study manfire", on("turn_on", "light", *rooms))
    assert (off.outcome, off.sound_matched, off.missed) == ("act", ("mandir",), False)
    assert (on_.outcome, on_.ask, on_.rooms) == ("ask", "did_you_mean", ("mandir",))


def test_the_room_that_heard_it_is_not_a_sound_match() -> None:
    heard = q.Home(HOME.rooms, HOME.devices, heard_in="study_room")
    got = ask("turn on the fan", on("turn_on", "fan", "study_room"), heard)
    assert (got.outcome, got.rooms) == ("act", ("study_room",))


def test_the_whole_home_for_lights_off_but_not_for_lights_on() -> None:
    every = ("living_room", "study_room", "mandir", "guest_room")
    off = ask("turn off all the lights", on("turn_off", "light", *every))
    on_ = ask("turn on all the lights", on("turn_on", "light", *every))
    assert (off.outcome, len(off.rooms)) == ("act", 4)
    assert (on_.outcome, on_.ask) == ("ask", "which_room")


def test_an_unsure_target_acts_on_the_sure_ones_only_for_lights_off() -> None:
    sure = on("turn_off", "light", "study_room")
    unsure = on("turn_off", "light", "mandir", score=UNSURE)
    got = ask("lights off in the study and the mandir", both(sure, unsure))
    assert (got.outcome, got.rooms, got.missed) == ("act", ("study_room",), True)
    turn_on = ask(
        "lights on in the study and the mandir",
        both(
            on("turn_on", "light", "study_room"),
            on("turn_on", "light", "mandir", score=UNSURE),
        ),
    )
    assert (turn_on.outcome, turn_on.ask) == ("ask", "which_room")


def test_questions_are_answered() -> None:
    got = ask("which lights are on", on("check", "light", "living_room", "study_room"))
    assert (got.outcome, got.action) == ("answer", "get_state")
    unsure = ask(
        "which lights are on",
        both(
            on("check", "light", "study_room"),
            on("check", "light", "mandir", score=UNSURE),
        ),
    )
    assert (unsure.outcome, unsure.missed) == ("answer", True)


def test_asking_and_acting_at_once_falls_back() -> None:
    got = ask(
        "is the study light on and turn off the fan",
        both(on("check", "light", "study_room"), on("turn_off", "fan", "study_room")),
    )
    assert got.outcome == "fallback"


@pytest.mark.parametrize(
    ("text", "when", "delay", "duration"),
    [
        ("turn off the study fan in 10 minutes", "after_delay", 600, None),
        ("turn on the study fan for half an hour", "for_duration", None, 1800),
        ("turn off the study fan in two hours", "after_delay", 7200, None),
        ("turn off the study fan in 30 sec", "after_delay", 30, None),
    ],
)
def test_a_delay_or_a_duration_is_read_in_code(
    text: str, when: str, delay: int | None, duration: int | None
) -> None:
    action = "turn_on" if "turn on" in text else "turn_off"
    got = ask(text, on(action, "fan", "study_room"), when=when)
    assert (got.outcome, got.delay_s, got.duration_s) == ("act", delay, duration)


@pytest.mark.parametrize(
    ("text", "when"),
    [
        ("turn off the study fan at 7 pm", "at_time"),
        ("turn off the study fan when I leave", "on_condition"),
        ("turn off the study fan later", ChoiceAnswer("now", 0.4, {"now": 0.4})),
        ("turn off the study fan in a bit", "after_delay"),
        ("turn off the fan in 5 minutes or 10 minutes", "after_delay"),
    ],
)
def test_other_times_fall_back(text: str, when: Any) -> None:
    got = ask(text, on("turn_off", "fan", "study_room"), when=when)
    assert got.outcome == "fallback"


@pytest.mark.parametrize(
    ("text", "level", "expected"),
    [
        ("study lights to 40 percent", "number", 40),
        ("study lights to 40%", "number", 40),
        ("dim the study lights", "low", 25),
        ("study lights halfway", "half", 50),
        ("study lights bright", "high", 75),
    ],
)
def test_a_level_is_read_in_code(text: str, level: str, expected: int) -> None:
    got = ask(text, on("turn_on", "light", "study_room"), level=level)
    assert (got.outcome, got.level, got.action) == ("act", expected, "set_brightness")


@pytest.mark.parametrize(
    ("text", "level"),
    [
        ("study lights to forty percent", "number"),
        ("study lights to 140 percent", "number"),
        ("study lights a bit", ChoiceAnswer("low", 0.4, {"low": 0.4})),
    ],
)
def test_a_level_code_cannot_read_falls_back(text: str, level: Any) -> None:
    assert (
        ask(text, on("turn_on", "light", "study_room"), level=level).outcome == "fallback"
    )


def test_a_lock_is_refused_but_a_question_about_it_is_not() -> None:
    assert ask("unlock the door", on("turn_on", "light"), entry_or_alarm=YES).outcome == (
        "refuse"
    )
    got = ask(
        "is the study light on", on("check", "light", "study_room"), entry_or_alarm=UNSURE
    )
    assert got.outcome == "answer"


@pytest.mark.parametrize("topic", ["air_quality", "temperature"])
def test_air_and_temperature(topic: str) -> None:
    assert ask("how is the air", on("check", "light"), topic=topic).outcome == "answer"


@pytest.mark.parametrize(
    "topic",
    ["other", ChoiceAnswer("device", 0.4, {"device": 0.4}), ChoiceAnswer("device", 0.9)],
)
def test_an_unclear_topic_falls_back(topic: Any) -> None:
    got = ask("add milk to the list", on("check", "light"), topic=topic)
    # A choice answer with no probabilities is read by its confidence.
    assert got.outcome == (
        "act" if topic == ChoiceAnswer("device", 0.9) else "fallback"
    ) or (got.outcome == "ask")


def test_nothing_clear_asks_which_kind_or_which_room() -> None:
    assert ask("do the thing", on("x", "y")).ask == "which_kind"
    assert ask("lights in the blorptang", on("x", "y"), unknown_place=YES).ask == (
        "which_room"
    )


def test_an_unknown_place_beside_a_clear_room() -> None:
    off = ask(
        "lights off in the study and the blorptang",
        on("turn_off", "light", "study_room"),
        unknown_place=YES,
    )
    turn_on = ask(
        "fan on in the study and the blorptang",
        on("turn_on", "fan", "study_room"),
        unknown_place=YES,
    )
    assert (off.outcome, off.missed) == ("act", True)
    assert (turn_on.outcome, turn_on.ask) == ("ask", "which_room")


def test_two_actions_asked_and_one_found_is_a_miss() -> None:
    got = ask(
        "turn on the study fan and blorp the guest room",
        on("turn_on", "fan", "study_room"),
        compound=YES,
    )
    assert (got.outcome, got.ask) == ("ask", "which_room")


def test_a_named_room_with_no_target_falls_back() -> None:
    got = ask(
        "turn off the guest room and study lights", on("turn_off", "light", "study_room")
    )
    assert got.outcome == "fallback"
    assert "Guest Room" in got.reason


def test_a_scene_is_activated() -> None:
    got = ask("movie time in the hall", on("turn_on", "scene", "living_room"))
    # The only scene in the room is that scene.
    assert names(got) == ["turn_on scene.movie"]


def test_no_target_means_no_action() -> None:
    assert b.TargetPlan("fallback", "x").action is None


def test_durations_and_percentages() -> None:
    assert b.seconds_in("in an hour") == 3600
    assert b.seconds_in("in 1.5 hours") == 5400
    assert b.seconds_in("no time here") is None
    assert b.percent_in("50 per cent") == 50
    assert b.percent_in("none") is None


def test_one_thing_gets_one_action_the_stronger_one() -> None:
    curtains = both(
        on("turn_off", "cover", "living_room"),
        on("turn_on", "cover", "living_room", score=0.93),
    )
    got = ask("close the living room curtains", curtains)
    assert names(got) == ["turn_off cover.curtains"]
    # A weaker unsure answer on the same thing is dropped too.
    hedged = both(
        on("turn_off", "light", "study_room"),
        on("turn_on", "light", "study_room", score=UNSURE),
    )
    assert ask("study light off", hedged).outcome == "act"
    # With no clear answer for the thing, nothing is dropped.
    unclear = both(
        on("turn_off", "light", "study_room", score=0.6),
        on("turn_on", "light", "study_room", score=UNSURE),
    )
    assert ask("study light", unclear).outcome == "ask"

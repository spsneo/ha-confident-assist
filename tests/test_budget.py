"""The daily token budget: what it counts, when it resets, and what it keeps."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from custom_components.confident_assist.core.budget import Budget


async def test_a_new_day_starts_from_zero(hass: HomeAssistant) -> None:
    budget = Budget(hass, "entry", 1000)
    budget.record(400)
    budget.roll_over(budget.day)
    assert budget.input_tokens == 400

    budget.roll_over(budget.day + timedelta(days=1))
    assert (budget.calls, budget.input_tokens) == (0, 0)
    assert budget.remaining() == 1000


async def test_no_limit_has_nothing_remaining_and_refuses_nothing(
    hass: HomeAssistant,
) -> None:
    budget = Budget(hass, "entry", 0)
    budget.record(10**9)
    assert budget.remaining() == 0
    assert not budget.would_exceed_with(10**9)


async def test_the_total_survives_a_restart_on_the_same_day(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    first = Budget(hass, "entry", 1000)
    first.record(300)
    await first.async_flush()

    again = Budget(hass, "entry", 1000)
    await again.async_load()
    assert (again.calls, again.input_tokens) == (1, 300)


async def test_yesterdays_total_is_not_loaded(
    hass: HomeAssistant, hass_storage: dict[str, Any]
) -> None:
    yesterday = dt_util.now().date() - timedelta(days=1)
    hass_storage["confident_assist.entry.budget"] = {
        "version": 1,
        "data": {"day": yesterday.isoformat(), "calls": 9, "input_tokens": 900},
    }
    budget = Budget(hass, "entry", 1000)
    await budget.async_load()
    assert budget.input_tokens == 0

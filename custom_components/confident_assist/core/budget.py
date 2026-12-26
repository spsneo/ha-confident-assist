"""The daily token budget, so a runaway satellite cannot run up a bill.

The count is what the decision API reported, not an estimate, and it is saved:
a restart or a reload that cleared it would make the daily budget meaningless.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from math import ceil
from typing import Any, Final

from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from homeassistant.util import dt as dt_util

STORAGE_VERSION: Final = 1
# A burst of sentences makes one write, not one per sentence.
SAVE_DELAY: Final = 15

# A provider's estimate is a tripwire, not a bill. Sixteen live commands of one
# shape varied by 3% on Jev, so 20% is well past real variation. High refuses the
# last sentence of the day early; low lets a day end over the budget.
ESTIMATE_MARGIN: Final = 1.2


class Budget:
    """The input tokens one config entry has spent today, against its limit."""

    def __init__(self, hass: HomeAssistant, entry_id: str, limit: int) -> None:
        self.limit = limit
        self.day = dt_util.now().date()
        self.calls = 0
        self.input_tokens = 0
        # Estimates of requests still in flight. Two sentences at once each saw the
        # same total, so both fitted, and together they went over.
        self.reserved = 0
        self._store: Store[dict[str, Any]] = Store(
            hass, STORAGE_VERSION, f"confident_assist.{entry_id}.budget"
        )

    async def async_load(self) -> None:
        """Take the saved totals, if they are today's."""
        stored = await self._store.async_load()
        if not stored or stored.get("day") != self.day.isoformat():
            return
        self.calls = int(stored.get("calls", 0))
        self.input_tokens = int(stored.get("input_tokens", 0))

    async def async_flush(self) -> None:
        """Write the totals now. A pending delayed write dies with the entry."""
        await self._store.async_save(self._stored())

    def _stored(self) -> dict[str, Any]:
        return {
            "day": self.day.isoformat(),
            "calls": self.calls,
            "input_tokens": self.input_tokens,
        }

    def roll_over(self, today: date) -> None:
        if today != self.day:
            self.day = today
            self.calls = 0
            self.input_tokens = 0
            self._store.async_delay_save(self._stored, SAVE_DELAY)

    @staticmethod
    def with_margin(estimate: int) -> int:
        return ceil(estimate * ESTIMATE_MARGIN)

    def would_exceed_with(self, estimate: int) -> bool:
        """Whether a request of this size would end the day over the limit.

        The check is on this request, not on what is spent so far. Otherwise the
        last request of the day goes through whole and passes the limit.
        """
        return (
            self.limit > 0 and self.input_tokens + self.reserved + estimate > self.limit
        )

    def remaining(self) -> int:
        """Tokens left today. Zero when there is no limit."""
        if self.limit <= 0:
            return 0
        return max(self.limit - self.input_tokens - self.reserved, 0)

    @contextmanager
    def reservation(self, estimate: int) -> Iterator[None]:
        """Hold the estimate against the limit until the request comes back."""
        self.reserved += estimate
        try:
            yield
        finally:
            self.reserved -= estimate

    def record(self, input_tokens: int) -> None:
        self.calls += 1
        self.input_tokens += input_tokens
        self._store.async_delay_save(self._stored, SAVE_DELAY)

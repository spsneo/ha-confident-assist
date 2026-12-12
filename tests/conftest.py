"""Fixtures shared by every test. Nothing here calls a real API.

The Jev provider runs the real typesafe-sdk client, but over an httpx2
MockTransport, so the request each test sends is the one the SDK would send,
and nothing leaves the machine.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx2
import pytest
import typesafe_sdk as ts
from homeassistant.const import CONF_API_KEY
from homeassistant.core import HomeAssistant
from homeassistant.setup import async_setup_component
from pytest_homeassistant.common import MockConfigEntry

from custom_components.confident_assist.const import (
    CONF_DECISION_PROVIDER,
    CONF_FALLBACK_AGENT,
    CONF_FALLBACK_PROVIDER,
    DOMAIN,
)
from custom_components.confident_assist.providers.decision.jev import (
    CONF_ENDPOINT,
    JevDecision,
)
from custom_components.confident_assist.providers.types import Decision, Usage

FALLBACK = "conversation.home_assistant"
API_KEY = "test-key-not-a-real-one"

DATA = {CONF_DECISION_PROVIDER: "jev", CONF_ENDPOINT: "typesafe", CONF_API_KEY: API_KEY}
OPTIONS = {CONF_FALLBACK_PROVIDER: "ha_agent", CONF_FALLBACK_AGENT: FALLBACK}


def answered(answers: dict[str, Any], input_tokens: int = 40) -> httpx2.Response:
    """A /v1/systemone reply, as the API sends it."""
    return httpx2.Response(
        200,
        json={
            "model": "jev-1.14.0",
            "usage": {"input_tokens": input_tokens, "output_tokens": 3},
            "answers": answers,
        },
    )


PROBE_ANSWER = {"probe": {"type": "noul", "noul": 0.97}}


@dataclass
class FakeApi:
    """What the fake server received, and how it answers."""

    reply: Callable[[httpx2.Request], httpx2.Response] = field(
        default=lambda request: answered(PROBE_ANSWER)
    )
    requests: list[httpx2.Request] = field(default_factory=list)
    clients: list[dict[str, Any]] = field(default_factory=list)

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.reply(request)

    def body(self, index: int = -1) -> dict[str, Any]:
        """The JSON body of a request, decompressed if the SDK compressed it."""
        request = self.requests[index]
        content = request.content
        if request.headers.get("content-encoding") == "zstd":
            from compression import zstd

            content = zstd.decompress(content)
        result: dict[str, Any] = json.loads(content)
        return result


@pytest.fixture
def api() -> Iterator[FakeApi]:
    fake = FakeApi()
    real = ts.AsyncTypeSafeClient

    def build(**kwargs: Any) -> ts.AsyncTypeSafeClient:
        fake.clients.append(kwargs)
        return real(**kwargs, transport=httpx2.MockTransport(fake.handle))

    with patch(
        "custom_components.confident_assist.providers.decision.jev.ts.AsyncTypeSafeClient",
        partial(build),
    ):
        yield fake


@pytest.fixture(autouse=True)
async def homeassistant_component(hass: HomeAssistant) -> None:
    """A real instance always has these, and conversation reads them."""
    assert await async_setup_component(hass, "homeassistant", {})
    assert await async_setup_component(hass, "conversation", {})


@pytest.fixture
def entry(hass: HomeAssistant, api: FakeApi) -> MockConfigEntry:
    entry = MockConfigEntry(
        domain=DOMAIN, title="Confident Assist", data=DATA, options=OPTIONS
    )
    entry.add_to_hass(hass)
    return entry


@pytest.fixture
async def loaded(hass: HomeAssistant, entry: MockConfigEntry) -> MockConfigEntry:
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


# --- The core's tests: the decision provider answers what each test sets ---


def build_response(**answers: Any) -> Decision:
    return Decision(
        answers=answers,
        usage=Usage(input_tokens=321, output_tokens=42),
        model="jev-1.13.0",
    )


@pytest.fixture
def mock_client(api: FakeApi) -> Iterator[AsyncMock]:
    """Replace the decision provider's request, so a test sets each answer.

    The provider is still built and estimates its own requests; only the request
    itself is replaced. `ask.call_args.args` is (state, questions).
    """
    ask = AsyncMock(return_value=build_response())
    with patch.object(JevDecision, "ask", ask):
        holder = AsyncMock()
        holder.ask = ask
        yield holder


@pytest.fixture
def config_entry(hass: HomeAssistant) -> MockConfigEntry:
    """An entry with no fallback agent, so a sentence it does not act on is
    answered with "not understood"."""
    return MockConfigEntry(
        domain=DOMAIN,
        title="Confident Assist",
        data=DATA,
        options={CONF_FALLBACK_PROVIDER: "ha_agent"},
    )


@pytest.fixture
async def loaded_entry(
    hass: HomeAssistant, mock_client: AsyncMock, config_entry: MockConfigEntry
) -> MockConfigEntry:
    config_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(config_entry.entry_id)
    await hass.async_block_till_done()
    return config_entry

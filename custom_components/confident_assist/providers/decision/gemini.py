"""Gemini Decisions, Google's decision model, through its REST API.

There is no Google SDK here: the API is one POST, and Home Assistant's own aiohttp
session sends it, so the integration needs no new package.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any, Final

import aiohttp
import probatio as vol
from homeassistant.const import CONF_API_KEY, CONF_MODEL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import selector
from homeassistant.helpers.aiohttp_client import async_get_clientsession

from .._info import decision_info
from ..types import (
    Answer,
    Choice,
    ChoiceAnswer,
    Content,
    Decision,
    Noul,
    NoulAnswer,
    ProviderAuthError,
    ProviderError,
    ProviderNotFoundError,
    ProviderSettingsError,
    ProviderUnavailableError,
    Question,
    Score,
    ScoreAnswer,
    Usage,
)

URL: Final = "https://generativelanguage.googleapis.com/v1beta/decisions"
DEFAULT_MODEL: Final = "gemini-decision-2"

# A voice command waits on this call, and a late answer is worth less than the
# fallback agent's. So one short try and no retry, as the usage notes ask.
_TIMEOUT: Final = aiohttp.ClientTimeout(total=2.0)

# The setup probe. It is billed, a few dozen input tokens.
_PROBE: Final = {"probe": Noul("Is this text in English?")}

# Not yet measured against this API. Fewer bytes per token over-estimates, which
# is the safe side for the daily budget; the real count comes back in usage.
_BYTES_PER_TOKEN: Final = 2.8

# Google answers a key it does not know with 400, not 401, and names it here.
_BAD_KEY: Final = ("API_KEY_INVALID", "API key not valid")


def _text(content: Content) -> str:
    """Text for the API. A structured question goes as JSON, which the model reads."""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def _to_api(question: Question) -> dict[str, Any]:
    match question:
        case Noul():
            body: dict[str, Any] = {
                "type": "noul",
                "instructions": _text(question.question),
            }
            criteria = {
                f"{side}_description": _text(text)
                for side, text in (("true", question.true), ("false", question.false))
                if text is not None
            }
            if criteria:
                body["criteria"] = criteria
            return body
        case Choice():
            return {
                "type": "choice",
                "instructions": _text(question.question),
                # An empty description means the option key says it all.
                "criteria": {
                    key: "" if text is None else _text(text)
                    for key, text in question.options.items()
                },
            }
        case Score():
            return {
                "type": "score",
                "instructions": _text(question.question),
                "criteria": [_text(level) for level in question.levels],
            }


def _from_api(answer: Mapping[str, Any]) -> Answer | None:
    match answer.get("type"):
        case "noul":
            return NoulAnswer(noul=float(answer["noul"]))
        case "choice":
            return ChoiceAnswer(
                choice=answer["choice"],
                confidence=float(answer["confidence"]),
                probabilities={k: float(v) for k, v in answer["probabilities"].items()},
            )
        case "score":
            return ScoreAnswer(
                score=float(answer["score"]),
                confidence=float(answer["confidence"]),
                probabilities={
                    int(k): float(v) for k, v in answer["probabilities"].items()
                },
            )
    return None


def _error(status: int, reply: str) -> ProviderError:
    if status in (401, 403) or any(mark in reply for mark in _BAD_KEY):
        return ProviderAuthError(reply)
    # 404 is a model id the API does not know.
    if status == 404:
        return ProviderNotFoundError(reply)
    return ProviderUnavailableError(reply)


class GeminiDecision:
    """Requests through Home Assistant's shared aiohttp session."""

    def __init__(self, session: aiohttp.ClientSession, api_key: str, model: str) -> None:
        self._session = session
        self._api_key = api_key
        self._model = model

    def _body(
        self, state: Mapping[str, Any], questions: Mapping[str, Question]
    ) -> dict[str, Any]:
        return {
            "model": self._model,
            "input": json.dumps(state, ensure_ascii=False),
            "questions": {key: _to_api(q) for key, q in questions.items()},
        }

    async def ask(
        self, state: Mapping[str, Any], questions: Mapping[str, Question]
    ) -> Decision:
        try:
            async with self._session.post(
                URL,
                json=self._body(state, questions),
                headers={"x-goog-api-key": self._api_key},
                timeout=_TIMEOUT,
            ) as response:
                if response.status != 200:
                    raise _error(response.status, await response.text())
                data = await response.json()
        except TimeoutError as err:
            raise ProviderUnavailableError("No answer within 2 seconds") from err
        except aiohttp.ClientError as err:
            raise ProviderUnavailableError(str(err)) from err
        try:
            answers = {
                key: converted
                for key, answer in data["answers"].items()
                if (converted := _from_api(answer)) is not None
            }
            usage = data.get("usage", {})
            return Decision(
                answers=answers,
                usage=Usage(
                    input_tokens=int(usage.get("total_input_tokens", 0)),
                    output_tokens=int(usage.get("total_output_tokens", 0)),
                ),
                model=self._model,
            )
        except (KeyError, TypeError, ValueError, AttributeError) as err:
            raise ProviderUnavailableError(f"Unexpected answer: {err!r}") from err

    def estimate_tokens(
        self, state: Mapping[str, Any], questions: Mapping[str, Question]
    ) -> int:
        body = json.dumps(self._body(state, questions)).encode()
        return math.ceil(len(body) / _BYTES_PER_TOKEN)

    async def async_validate(self) -> None:
        await self.ask({"text": "ok"}, _PROBE)

    async def async_close(self) -> None:
        # The session is Home Assistant's, shared with other integrations.
        return


async def _create(hass: HomeAssistant, settings: Mapping[str, Any]) -> GeminiDecision:
    if not settings.get(CONF_API_KEY):
        raise ProviderSettingsError(CONF_API_KEY, "key_required")
    return GeminiDecision(
        async_get_clientsession(hass),
        settings[CONF_API_KEY],
        settings.get(CONF_MODEL) or DEFAULT_MODEL,
    )


def _schema(hass: HomeAssistant, settings: Mapping[str, Any]) -> vol.Schema:
    return vol.Schema(
        {
            vol.Optional(
                CONF_API_KEY, description={"suggested_value": settings.get(CONF_API_KEY)}
            ): selector.TextSelector(
                selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
            ),
            vol.Optional(
                CONF_MODEL, description={"suggested_value": settings.get(CONF_MODEL)}
            ): str,
        }
    )


GEMINI = decision_info("gemini", _schema, _create)

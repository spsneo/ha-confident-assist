"""Jev, TypeSafe's decision model, through the official typesafe-sdk.

Three endpoints speak the same /v1/systemone API: TypeSafe itself, OpenRouter
and a server of your own. They differ only in address, model and price, so one
provider covers all three.

This is the only module that imports typesafe_sdk.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any, Final

import probatio as vol
import typesafe_sdk as ts
from homeassistant.const import CONF_API_KEY, CONF_MODEL, CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import selector

from .._info import decision_info
from ..types import (
    Answer,
    Choice,
    ChoiceAnswer,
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

_LOGGER = logging.getLogger(__name__)

CONF_ENDPOINT: Final = "endpoint"

# The setup probe's own words. It is billed, about 40 input tokens on TypeSafe.
_PROBE: Final = {"probe": Noul("Is this text in English?")}

# Bytes of request body per input token, before any call has been measured.
# Measured on the HA-Jev fork against the live API: the conversation request
# bills at about 2.8 bytes per token, and fewer bytes per token over-estimates,
# which is the safe side for a budget.
_BYTES_PER_TOKEN: Final = 2.8
# Every request is billed a fixed part on top of its body. Measured on the fork:
# two requests of 137 and 613 bytes were billed 279 and 377 tokens, which puts
# the fixed part at about 250. Without it, a 138 byte request was estimated at 70
# tokens and billed 278.
_OVERHEAD_TOKENS: Final = 250

# A voice command waits on this call. The SDK's default of two retries with
# backoff can hold a sentence for many seconds; one quick retry covers a dropped
# connection without that.
_RETRY: Final = ts.RetryPolicy(max_retries=1, backoff_initial=0.2, backoff_max=0.5)
_TIMEOUT: Final = 8.0


@dataclass(frozen=True, slots=True)
class Endpoint:
    """An address that speaks /v1/systemone, and its default model.

    A base_url of None means the user names the address: a server of their own.
    """

    base_url: str | None
    model: str
    key_required: bool


# Each one answered the setup probe live (HA-Jev fork, October 2026).
ENDPOINTS: Final[dict[str, Endpoint]] = {
    "typesafe": Endpoint(ts.constants.DEFAULT_BASE_URL, ts.constants.DEFAULT_MODEL, True),
    "openrouter": Endpoint("https://openrouter.ai/api", "~typesafe/jev-latest", True),
    "local": Endpoint(None, ts.constants.DEFAULT_MODEL, False),
}

# The SDK refuses an empty key, and a server of your own may take none.
_NO_KEY: Final = "none"


def _to_sdk(question: Question) -> ts.Noul | ts.Choice | ts.Score:
    match question:
        case Noul():
            criteria: ts.NoulCriteria | None = None
            if question.true is not None or question.false is not None:
                criteria = {"true": question.true, "false": question.false}
            return ts.Noul(instructions=question.question, criteria=criteria)
        case Choice():
            return ts.Choice(instructions=question.question, criteria=question.options)
        case Score():
            return ts.Score(instructions=question.question, criteria=question.levels)


def _from_sdk(
    answer: ts.NoulAnswer | ts.ChoiceAnswer | ts.ScoreAnswer | ts.BoxAnswer,
) -> Answer | None:
    match answer:
        case ts.NoulAnswer():
            return NoulAnswer(noul=answer.noul)
        case ts.ChoiceAnswer():
            return ChoiceAnswer(
                choice=answer.choice,
                confidence=answer.confidence,
                probabilities=dict(answer.probabilities),
            )
        case ts.ScoreAnswer():
            return ScoreAnswer(
                score=answer.score,
                confidence=answer.confidence,
                probabilities=dict(answer.probabilities),
            )
    # A box needs an image, which this agent never sends.
    return None


def _error(err: ts.TypeSafeError) -> ProviderError:
    reply = str(err)
    if isinstance(err, ts.TypeSafeAuthenticationError | ts.TypeSafePermissionDeniedError):
        return ProviderAuthError(reply)
    # 404 is an address with nothing on that path; 400 and 422 on a fixed probe
    # mean the only free part, the model id, is wrong.
    if isinstance(
        err,
        ts.TypeSafeNotFoundError
        | ts.TypeSafeBadRequestError
        | ts.TypeSafeUnprocessableEntityError,
    ):
        return ProviderNotFoundError(reply)
    if isinstance(err, ts.TypeSafeAPIError | ts.TypeSafeAPIConnectionError):
        return ProviderUnavailableError(reply)
    # Raised before sending: the key has characters the API never accepts.
    return ProviderAuthError(reply)


class JevDecision:
    """One SDK client per config entry, reused for every request."""

    def __init__(self, client: ts.AsyncTypeSafeClient, model: str) -> None:
        self._client = client
        self._model = model

    async def ask(
        self, state: Mapping[str, Any], questions: Mapping[str, Question]
    ) -> Decision:
        try:
            response = await self._client.system_one(
                state=dict(state),
                questions={key: _to_sdk(q) for key, q in questions.items()},
                model=self._model,
            )
        except ts.TypeSafeError as err:
            raise _error(err) from err
        answers = {
            key: converted
            for key, answer in response.answers.items()
            if (converted := _from_sdk(answer)) is not None
        }
        return Decision(
            answers=answers,
            usage=Usage(
                input_tokens=response.usage.input_tokens or 0,
                output_tokens=response.usage.output_tokens or 0,
            ),
            model=response.model,
        )

    def estimate_tokens(
        self, state: Mapping[str, Any], questions: Mapping[str, Question]
    ) -> int:
        body = {
            "state": state,
            "model": self._model,
            "questions": {
                key: _to_sdk(q).model_dump(mode="json") for key, q in questions.items()
            },
        }
        return _OVERHEAD_TOKENS + math.ceil(
            len(json.dumps(body).encode()) / _BYTES_PER_TOKEN
        )

    async def async_validate(self) -> None:
        await self.ask({"text": "ok"}, _PROBE)

    async def async_close(self) -> None:
        await self._client.aclose()


def settings_for(endpoint: str, settings: Mapping[str, Any]) -> tuple[str, str, str]:
    """The address, model and key to use. An empty field is the endpoint's own."""
    known = ENDPOINTS[endpoint]
    base_url = (settings.get(CONF_URL) or known.base_url or "").rstrip("/")
    model = settings.get(CONF_MODEL) or known.model
    api_key = settings.get(CONF_API_KEY) or _NO_KEY
    return base_url, model, api_key


async def _create(hass: HomeAssistant, settings: Mapping[str, Any]) -> JevDecision:
    endpoint = settings[CONF_ENDPOINT]
    if ENDPOINTS[endpoint].key_required and not settings.get(CONF_API_KEY):
        # A hosted endpoint answers 401 to no key, so say so before asking it.
        raise ProviderSettingsError(CONF_API_KEY, "key_required")
    if ENDPOINTS[endpoint].base_url is None and not settings.get(CONF_URL):
        raise ProviderSettingsError(CONF_URL, "url_required")
    base_url, model, api_key = settings_for(endpoint, settings)
    try:
        # The client loads the system's certificates when it is built, which Home
        # Assistant reports as blocking the event loop.
        client = await hass.async_add_executor_job(
            partial(
                ts.AsyncTypeSafeClient,
                api_key=api_key,
                base_url=base_url,
                model=model,
                retry=_RETRY,
                timeout=_TIMEOUT,
            )
        )
    except ts.TypeSafeError as err:
        raise _error(err) from err
    return JevDecision(client, model)


def _schema(hass: HomeAssistant, settings: Mapping[str, Any]) -> vol.Schema:
    # No defaults on the address and model: a default is one endpoint's value,
    # and it would win after a switch to another endpoint.
    return vol.Schema(
        {
            vol.Required(
                CONF_ENDPOINT, default=settings.get(CONF_ENDPOINT, "typesafe")
            ): selector.SelectSelector(
                selector.SelectSelectorConfig(
                    options=list(ENDPOINTS), translation_key=CONF_ENDPOINT
                )
            ),
            vol.Optional(
                CONF_API_KEY, description={"suggested_value": settings.get(CONF_API_KEY)}
            ): selector.TextSelector(
                selector.TextSelectorConfig(type=selector.TextSelectorType.PASSWORD)
            ),
            vol.Optional(
                CONF_URL, description={"suggested_value": settings.get(CONF_URL)}
            ): selector.TextSelector(
                selector.TextSelectorConfig(type=selector.TextSelectorType.URL)
            ),
            vol.Optional(
                CONF_MODEL, description={"suggested_value": settings.get(CONF_MODEL)}
            ): str,
        }
    )


JEV = decision_info("jev", _schema, _create)

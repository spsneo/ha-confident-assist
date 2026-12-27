"""The Assist agent: one decision request per sentence, then an intent or the fallback.

What it does that a sentence matcher cannot: it understands a command that was not
phrased the way a template expected. What it does that an LLM agent does not: it
sends one typed request, costs a fraction of a cent, and gets back a confidence it
can refuse to act on.

Three rules shape it.

The house it sees is the Assist exposure list and nothing wider. The user already
decided which entities a voice assistant may touch.

Every command it understands runs a built-in intent, not an action call. Intents
carry Home Assistant's own matching, spoken replies in every language and
permission checks.

Anything it is not sure about goes to the fallback whole, with nothing done
first. A voice assistant that half-acts is worse than one that says it did not
understand.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import Any, Literal

from homeassistant.components import conversation
from homeassistant.const import MATCH_ALL
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import intent as ha_intent
from homeassistant.helpers.chat_session import CONVERSATION_TIMEOUT
from homeassistant.helpers.device_registry import DeviceEntryType, DeviceInfo
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.util import dt as dt_util
from homeassistant.util import language as language_util

from . import ConfidentAssistConfigEntry, RuntimeData
from .const import (
    CONF_ALLOW_WHOLE_HOME,
    CONF_MIN_CONFIDENCE,
    DEFAULT_MIN_CONFIDENCE,
    DOMAIN,
    MAX_ENTITIES,
)
from .core.budget import Budget
from .core.interpret import (
    ACTIONS,
    NONE,
    Interpretation,
    build_questions,
    interpret,
    level_questions,
    read_level,
    spoken_name,
)
from .core.memory import Memory, Turn
from .core.snapshot import HomeSnapshot, async_heard_in, async_snapshot
from .core.speech import (
    async_lines,
    async_status_lines,
    many_answer,
    render_action_answer,
    speak_the_answer,
    status_answer,
)
from .providers.types import (
    Choice,
    ChoiceAnswer,
    Decision,
    Noul,
    NoulAnswer,
    ProviderAuthError,
    ProviderError,
    Question,
)

_LOGGER = logging.getLogger(__name__)

PARALLEL_UPDATES = 0


@dataclass(slots=True)
class _Asked:
    """A decision, and how long it took."""

    decision: Decision
    latency_ms: float


class _Steps:
    """How long each step of one sentence took, in ms, for the trace.

    The decision request is only one step. A slow snapshot of a large house or a
    slow action is as audible as a slow request, and a trace without the other
    steps hides them.
    """

    def __init__(self) -> None:
        self.times: dict[str, float] = {}
        self._started = self._last = time.monotonic()

    def done(self, step: str) -> None:
        now = time.monotonic()
        self.times[step] = round((now - self._last) * 1000, 1)
        self._last = now

    def total(self) -> None:
        self.times["total"] = round((time.monotonic() - self._started) * 1000, 1)


@dataclass(slots=True)
class _Pending:
    """A command held while the agent asks which device it meant."""

    text: str
    asked: _Asked
    snapshot: HomeSnapshot
    candidates: tuple[str, str]
    expires: datetime = field(
        default_factory=lambda: dt_util.utcnow() + CONVERSATION_TIMEOUT
    )


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfidentAssistConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    async_add_entities([ConfidentAssistEntity(entry)])


class ConfidentAssistEntity(conversation.ConversationEntity):
    """Answers one sentence: act when sure, else hand it to the fallback."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_supported_features = conversation.ConversationEntityFeature.CONTROL

    def __init__(self, entry: ConfidentAssistConfigEntry) -> None:
        self._entry = entry
        self._attr_unique_id = entry.entry_id
        self._attr_device_info = DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name=entry.title,
            entry_type=DeviceEntryType.SERVICE,
        )
        # Conversation id to the command waiting on its reply.
        self._pending: dict[str, _Pending] = {}
        # Conversation id to what its last turn was about, for "turn them off".
        self._memory = Memory()

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """The decision API reads any language, and the intents speak it."""
        return MATCH_ALL

    @property
    def _runtime(self) -> RuntimeData:
        return self._entry.runtime_data

    @property
    def _min_confidence(self) -> float:
        return float(self._entry.options.get(CONF_MIN_CONFIDENCE, DEFAULT_MIN_CONFIDENCE))

    @property
    def _allow_whole_home(self) -> bool:
        return bool(self._entry.options.get(CONF_ALLOW_WHOLE_HOME, False))

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        result = await self._handle(user_input, chat_log)
        # The chat session's id continues the conversation; the caller's may be
        # None or expired. The reply carries it, so the next sentence reaches the
        # same memory.
        result.conversation_id = chat_log.conversation_id
        return result

    async def _handle(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        self._runtime.budget.roll_over(dt_util.now().date())
        steps = _Steps()
        if (pending := self._take_pending(chat_log.conversation_id)) is not None:
            resolved = await self._resolve(user_input, chat_log, pending)
            if resolved is not None:
                return resolved

        heard_in = async_heard_in(
            self.hass, user_input.satellite_id, user_input.device_id
        )
        # Read before the snapshot, so the devices "them" means stay inside the cap
        # however few words the sentence shares with them.
        last = self._memory.get(chat_log.conversation_id)
        snapshot = async_snapshot(
            self.hass,
            MAX_ENTITIES,
            user_input.text,
            heard_in,
            remembered=frozenset(last.devices) if last is not None else (),
        )
        steps.done("snapshot")
        if not snapshot.entities:
            return await self._fall_back(
                user_input, chat_log, "no entities are exposed to Assist"
            )

        # A conversation with nothing to follow asks what it asked before memory,
        # and the memory's bytes go through the same budget check.
        questions = build_questions(
            user_input.text, snapshot, MAX_ENTITIES, follow_up=last is not None
        )
        state = snapshot.as_input() | {"command": user_input.text}
        if last is not None:
            state["last_turn"] = last.describe()
        steps.done("questions")
        asked = await self._ask(user_input, chat_log, state, questions)
        if isinstance(asked, conversation.ConversationResult):
            return asked
        steps.done("decision")
        response = asked.decision

        decision = interpret(
            response,
            user_input.text,
            snapshot,
            self._min_confidence,
            heard_in=heard_in,
            last=last,
        )
        steps.done("interpret")
        followed: dict[str, Any] = {}
        if last is not None:
            followed = {
                "last_said": last.text,
                # How sure the decision API was, so a follow-up that was not taken
                # can be told apart from one it never saw.
                **{
                    key: answer.noul
                    for key in ("refers_back", "same_again")
                    if isinstance(answer := response.answers.get(key), NoulAnswer)
                },
                "remembered_names": [
                    described.name
                    for entity_id in decision.remembered
                    if (described := snapshot.by_id(entity_id)) is not None
                ],
            }
        self._trace(
            chat_log,
            asked,
            {
                "text": user_input.text,
                "exposed_entities": len(snapshot.entities),
                "left_out_by_cap": snapshot.left_out,
                **asdict(decision),
                **followed,
                # The same dict, so the act step still lands in the kept trace.
                "steps": steps.times,
            },
        )

        if decision.candidates is not None:
            result = await self._ask_which(
                user_input,
                chat_log,
                _Pending(user_input.text, asked, snapshot, decision.candidates),
            )
        else:
            result = await self._act(
                user_input, chat_log, decision, user_input.text, snapshot
            )
        steps.done("act")
        steps.total()
        return result

    async def _ask(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        state: dict[str, Any],
        questions: dict[str, Question],
    ) -> _Asked | conversation.ConversationResult:
        """One decision request, inside the budget. A result means no answer."""
        provider = self._runtime.decision
        budget: Budget = self._runtime.budget
        # A satellite that mishears a wake word all night is the runaway the budget
        # exists to stop. The check is on this request's estimate, so the last
        # sentence of the day cannot take the total past the limit.
        estimate = Budget.with_margin(provider.estimate_tokens(state, questions))
        if budget.would_exceed_with(estimate):
            return await self._fall_back(
                user_input,
                chat_log,
                f"the daily token budget has {budget.remaining()} tokens left "
                f"and this sentence needs about {estimate}",
                "budget_spent",
            )

        started = time.monotonic()
        try:
            with budget.reservation(estimate):
                decision = await provider.ask(state, questions)
        except ProviderAuthError as err:
            _LOGGER.error("The decision API refused the API key: %s", err.reply)
            self._entry.async_start_reauth(self.hass)
            return await self._fall_back(
                user_input, chat_log, "the API key was refused", "auth_failed"
            )
        except ProviderError as err:
            _LOGGER.warning("The decision API did not answer: %s", err.reply)
            return await self._fall_back(
                user_input,
                chat_log,
                f"the decision API did not answer: {err.reply}",
                "unavailable",
            )
        budget.record(decision.usage.input_tokens)
        return _Asked(decision, (time.monotonic() - started) * 1000)

    def _trace(
        self,
        chat_log: conversation.ChatLog,
        asked: _Asked,
        record: dict[str, Any],
    ) -> None:
        """Keep what one request decided, for diagnostics and the Assist dialog."""
        trace = {
            "latency_ms": asked.latency_ms,
            "input_tokens": asked.decision.usage.input_tokens,
            **record,
        }
        self._runtime.traces.appendleft(trace)
        # The pipeline shows thinking_content under the reply in the Assist dialog,
        # and keeps it in the run's debug events. The delta goes to the listener
        # only, not into the log, so a fallback agent never reads it as something
        # said. It carries each answer's spread, because "why the office light" is
        # answered by the entity question and by nothing in the decision alone.
        if chat_log.delta_listener is not None:
            chat_log.delta_listener(
                chat_log,
                {
                    "role": "assistant",
                    "thinking_content": _reasoning(trace, asked.decision),
                },
            )

    # --- asking which device ---

    def _take_pending(self, conversation_id: str) -> _Pending | None:
        """The command waiting on this conversation's reply, if it is still live.

        It lasts as long as Home Assistant keeps the chat session, so a reply in a
        new session is never read as an answer.
        """
        now = dt_util.utcnow()
        for key in [k for k, v in self._pending.items() if v.expires < now]:
            del self._pending[key]
        return self._pending.pop(conversation_id, None)

    async def _ask_which(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        pending: _Pending,
    ) -> conversation.ConversationResult:
        """Ask which of two devices the command meant, and keep the command."""
        first, second = (pending.snapshot.by_id(e) for e in pending.candidates)
        assert first is not None and second is not None
        names = spoken_name(first, second)
        assert names is not None
        language = user_input.language or self.hass.config.language
        text = (await async_lines(self.hass, language))["which_device"].format(
            first=names[0], second=names[1]
        )
        self._pending[chat_log.conversation_id] = pending
        # The next turn carries the question it answers, and an LLM fallback reads
        # the same history.
        chat_log.async_add_assistant_content_without_tools(
            conversation.AssistantContent(agent_id=self.entity_id, content=text)
        )
        response = ha_intent.IntentResponse(language=user_input.language)
        response.async_set_speech(text)
        # A satellite opens the microphone again for the answer.
        return conversation.ConversationResult(
            response=response,
            conversation_id=chat_log.conversation_id,
            continue_conversation=True,
        )

    async def _resolve(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        pending: _Pending,
    ) -> conversation.ConversationResult | None:
        """Run the kept command on the device the reply picked.

        None when the reply picked neither, so it is handled as a new command:
        "no, the kitchen light" and "never mind, lock up" both are one.
        """
        snapshot = pending.snapshot
        options: dict[str, Any] = {
            entity_id: described.as_option()
            for entity_id in pending.candidates
            if (described := snapshot.by_id(entity_id)) is not None
        }
        options[NONE] = "Neither of these, or a different request"
        questions: dict[str, Question] = {
            "which": Choice("Which device does the reply pick?", options),
            # "Never mind, turn off the lamp in the bedroom" names one of the two,
            # so the choice alone picks it and the kept command would run on it.
            # Measured with Jev, twelve replies to "turn on the lamp": the six that
            # only pick a device scored 0.08 to 0.26 here, and the six that ask
            # for something else 0.91 to 0.97.
            "new_request": Noul(
                "Does the reply ask for something of its own, rather than only "
                "saying which device the command meant?",
                true="The reply is a new instruction, or changes what should happen",
                false="The reply only picks a device, however it is phrased",
            ),
        }
        state = {"command": pending.text, "reply": user_input.text}
        asked = await self._ask(user_input, chat_log, state, questions)
        if isinstance(asked, conversation.ConversationResult):
            return asked

        answer = asked.decision.answers.get("which")
        new_request = asked.decision.answers.get("new_request")
        picked = (
            answer.choice
            if isinstance(answer, ChoiceAnswer)
            and answer.choice in pending.candidates
            and answer.confidence >= self._min_confidence
            and not (isinstance(new_request, NoulAnswer) and new_request.noul >= 0.5)
            else None
        )
        self._trace(
            chat_log,
            asked,
            {"text": user_input.text, "answers_command": pending.text, "picked": picked},
        )
        if picked is None:
            return None

        # The first request's answers stand, with the device settled. The command
        # is read from its own sentence again, so a level it said still counts.
        settled = ChoiceAnswer(choice=picked, probabilities={picked: 1.0}, confidence=1.0)
        first = pending.asked.decision
        first = replace(first, answers={**first.answers, "entity": settled})
        decision = interpret(
            first, pending.text, snapshot, self._min_confidence, ask_back=False
        )
        return await self._act(user_input, chat_log, decision, pending.text, snapshot)

    # --- a level said in words ---

    async def _ask_level(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        decision: Interpretation,
        text: str,
    ) -> Interpretation | conversation.ConversationResult:
        """Ask for the level in "set the lamp to forty percent", one more request.

        Only a brightness command with no digit sends this, so no other command
        pays for it. It sends the sentence alone: 403 to 568 input tokens on Jev.
        """
        asked = await self._ask(
            user_input, chat_log, {"command": text}, level_questions()
        )
        if isinstance(asked, conversation.ConversationResult):
            return asked
        level = read_level(
            asked.decision, text, self._min_confidence, user_input.language
        )
        self._trace(chat_log, asked, {"text": text, "level_for": level})
        if level is None:
            return replace(
                decision,
                fallback=True,
                reason="a brightness was asked for but no level was said",
                needs_level=False,
            )
        slots = decision.slots | {"brightness": {"value": level}}
        return replace(decision, slots=slots, needs_level=False)

    # --- acting ---

    async def _act(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        decision: Interpretation,
        text: str,
        snapshot: HomeSnapshot,
    ) -> conversation.ConversationResult:
        """Carry out one decision, or say why not."""
        if decision.already_satisfied is not None:
            name, settled = decision.already_satisfied
            # "It is already on" is about that device, so "turn it off" can follow.
            if decision.already_entity is not None and (
                already := self.hass.states.get(decision.already_entity)
            ):
                self._remember(chat_log, decision, text, [already])
            return await self._speak(user_input, f"already_{settled}", name=name)

        if decision.needs_level:
            read = await self._ask_level(user_input, chat_log, decision, text)
            if isinstance(read, conversation.ConversationResult):
                return read
            decision = read

        if decision.should_fall_back:
            return await self._fall_back(user_input, chat_log, decision.reason)

        # The whole-home gate. "Turn everything off" is a real command and a safe
        # one: its worst case is a dark house. "Turn everything on" at 3 am, from a
        # sentence the model was only fairly sure of, asks first. A question
        # changes nothing, so "which curtains are closed" is not asked back.
        if decision.targets_everything:
            if (
                not self._allow_whole_home
                and decision.action != "turn_off"
                and decision.intent_type != ha_intent.INTENT_GET_STATE
            ):
                return await self._speak(user_input, "whole_house")
            # Home Assistant refuses "all" with no kind of device beside it.
            if "domain" not in decision.slots:
                return await self._speak(user_input, "which_kind")

        assert decision.intent_type is not None
        try:
            intent_response, acted = await self._run(user_input, decision, text)
        except ha_intent.MatchFailedError as err:
            # The model named something the intent could not find. That is a miss,
            # not a failure, so the fallback gets the sentence intact.
            _LOGGER.debug("intent %s matched nothing: %s", decision.intent_type, err)
            return await self._fall_back(
                user_input, chat_log, "the named target was not found"
            )
        except ha_intent.IntentHandleError as err:
            # Raised only when no entity succeeded, so nothing changed. A media
            # player with no turn_off does this, and the fallback may know a way.
            _LOGGER.debug("intent %s failed: %s", decision.intent_type, err)
            return await self._fall_back(
                user_input, chat_log, "the intent failed on every target", "intent_failed"
            )
        except ha_intent.IntentError as err:
            _LOGGER.error("intent %s failed: %s", decision.intent_type, err)
            # An error, so a satellite does not hear it as a command that went through.
            return await self._speak(
                user_input,
                "intent_failed",
                error=ha_intent.IntentResponseErrorCode.FAILED_TO_HANDLE,
            )

        language = user_input.language or self.hass.config.language
        # The devices a status answer named. A satellite listens again after one,
        # because "turn them off" is the likely next sentence.
        about: list[State] = []
        if intent_response.response_type is ha_intent.IntentResponseType.QUERY_ANSWER:
            if (
                decision.intent_type == ha_intent.INTENT_GET_STATE
                and language_util.matches(language, {"en"})
                and (
                    short := status_answer(
                        decision,
                        intent_response,
                        await async_status_lines(self.hass, language),
                    )
                )
                is not None
            ):
                spoken, about = short
                intent_response.async_set_speech(spoken)
                acted = about
            else:
                acted = list(intent_response.matched_states)
            await speak_the_answer(
                self.hass,
                intent_response,
                decision.intent_type,
                language,
                await async_lines(self.hass, language),
            )
        elif intent_response.response_type is ha_intent.IntentResponseType.ACTION_DONE:
            said = None
            if decision.each:
                # The status lines carry "a and b", which the list of names needs.
                lines = await async_status_lines(self.hass, language) | (
                    await async_lines(self.hass, language)
                )
                said = many_answer(decision, acted, snapshot, lines)
            elif not intent_response.speech:
                said = (
                    await render_action_answer(
                        self.hass,
                        intent_response,
                        decision.intent_type,
                        decision.slots,
                        language,
                    )
                    or (await async_lines(self.hass, language))["done"]
                )
            if said is not None:
                intent_response.async_set_speech(said)
        self._remember(chat_log, decision, text, acted)
        return conversation.ConversationResult(
            response=intent_response,
            conversation_id=chat_log.conversation_id,
            continue_conversation=bool(about),
        )

    def _remember(
        self,
        chat_log: conversation.ChatLog,
        decision: Interpretation,
        text: str,
        devices: Sequence[State],
    ) -> None:
        """Keep what this turn was about, in place of the last one."""
        domains = decision.slots.get("domain", {}).get("value") or [
            state.domain for state in devices
        ]
        if decision.rooms:
            where: tuple[str, ...] = tuple(decision.rooms)
        elif "area" in decision.slots:
            where = (decision.slots["area"]["value"],)
        elif "floor" in decision.slots:
            where = (decision.slots["floor"]["value"],)
        else:
            where = ()
        # "Turn on the lamp at 50%" ran HassLightSet, and the last turn says so.
        action = decision.action
        if decision.intent_type == ACTIONS["set_brightness"]:
            action = "set_brightness"
        # A repeat keeps the question it repeats. "And the guest room?" asks
        # nothing alone, and as the last turn each repeat in a chain left the
        # decision API less sure, until a room read as a new question.
        last = self._memory.get(chat_log.conversation_id)
        if decision.follow_up == "same_again" and last is not None:
            text = last.text
        self._memory.remember(
            chat_log.conversation_id,
            Turn(
                text=text,
                action=action,
                intent_type=decision.intent_type or ACTIONS.get(decision.action, ""),
                domains=tuple(dict.fromkeys(domains)),
                where=where,
                everything=decision.targets_everything,
                devices=tuple(state.entity_id for state in devices),
                names=tuple(state.name for state in devices),
                shape=decision.shape,
                asked_state=decision.asked_state,
            ),
        )

    async def _run(
        self,
        user_input: conversation.ConversationInput,
        decision: Interpretation,
        text: str,
    ) -> tuple[ha_intent.IntentResponse, list[State]]:
        """Run the intent once per room a state question names, once per
        remembered device, or once. Also give the states it acted on.

        Each run goes through Home Assistant's own intent, so its exposure check
        still decides. A room with nothing of the kind is left out, as is a
        remembered device that no longer matches or fails. Only when every run
        misses does the error go up. A read skips only a miss.
        """
        assert decision.intent_type is not None
        if decision.each:
            # Each device brings its own domain; the rest (a brightness) is shared.
            shared = {k: v for k, v in decision.slots.items() if k != "domain"}
            runs = [shared | own for own in decision.each]
        elif decision.rooms:
            runs = [decision.slots | {"area": {"value": room}} for room in decision.rooms]
        else:
            runs = [decision.slots]
        skipped: tuple[type[ha_intent.IntentError], ...] = (ha_intent.MatchFailedError,)
        if decision.intent_type not in (
            ha_intent.INTENT_GET_STATE,
            ha_intent.INTENT_GET_TEMPERATURE,
        ):
            skipped = (ha_intent.MatchFailedError, ha_intent.IntentHandleError)
        responses: list[ha_intent.IntentResponse] = []
        missed: ha_intent.IntentError | None = None
        for slots in runs:
            try:
                responses.append(
                    await ha_intent.async_handle(
                        self.hass,
                        DOMAIN,
                        decision.intent_type,
                        slots,
                        text,
                        user_input.context,
                        language=user_input.language,
                        assistant=conversation.DOMAIN,
                        device_id=user_input.device_id,
                        satellite_id=user_input.satellite_id,
                        conversation_agent_id=user_input.agent_id,
                    )
                )
            except ha_intent.IntentError as err:
                # Once a device has changed, the turn says what changed rather
                # than end in an error that sounds as if nothing did.
                if responses:
                    _LOGGER.warning(
                        "intent %s failed on one target after another changed: %s",
                        decision.intent_type,
                        err,
                    )
                    continue
                if len(runs) == 1 or not isinstance(err, skipped):
                    raise
                missed = err
        if not responses:
            assert missed is not None
            raise missed
        acted: dict[str, State] = {}
        for response in responses:
            done = {
                target.id
                for target in response.success_results
                if target.type is ha_intent.IntentResponseTargetType.ENTITY
            }
            for state in response.matched_states:
                if not done or state.entity_id in done:
                    acted.setdefault(state.entity_id, state)
        first, *others = responses
        if others:
            matched = {s.entity_id: s for r in responses for s in r.matched_states}
            unmatched = {
                s.entity_id: s
                for r in responses
                for s in r.unmatched_states
                if s.entity_id not in matched
            }
            first.async_set_states(list(matched.values()), list(unmatched.values()))
        return first, list(acted.values())

    # --- the two ways out ---

    async def _fall_back(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
        why: str,
        line: str = "not_understood",
    ) -> conversation.ConversationResult:
        """Hand the whole sentence to the fallback, with nothing done.

        With nobody to hand it to, say why, so a spent budget or a refused key is
        not heard as a sentence the model failed to understand.
        """
        _LOGGER.debug("falling back because %s", why)
        result = await self._runtime.fallback.async_converse(user_input, chat_log)
        if result is not None:
            return result
        # An error, as the default agent answers one. A satellite and the Assist
        # dialog take an action_done reply as a command that went through.
        code = (
            ha_intent.IntentResponseErrorCode.NO_INTENT_MATCH
            if line == "not_understood"
            else ha_intent.IntentResponseErrorCode.FAILED_TO_HANDLE
        )
        return await self._speak(user_input, line, error=code)

    async def _speak(
        self,
        user_input: conversation.ConversationInput,
        key: str,
        error: ha_intent.IntentResponseErrorCode | None = None,
        **placeholders: str,
    ) -> conversation.ConversationResult:
        """Say one of the agent's own lines, with its placeholders filled in."""
        language = user_input.language or self.hass.config.language
        text = (await async_lines(self.hass, language))[key].format(**placeholders)
        response = ha_intent.IntentResponse(language=user_input.language)
        if error is None:
            response.async_set_speech(text)
        else:
            response.async_set_error(error, text)
        return conversation.ConversationResult(
            response=response, conversation_id=user_input.conversation_id
        )


def _reasoning(trace: Mapping[str, Any], response: Decision) -> str:
    """The trace as lines a person reads in the Assist dialog."""
    if "level_for" in trace:
        lines = [f"Decision: the level said in words, {trace['level_for'] or 'not read'}"]
    elif "answers_command" in trace:
        lines = [
            f'Decision: a reply to "{trace["answers_command"]}", '
            f"picked {trace['picked'] or 'neither'}"
        ]
    else:
        lines = [
            f"Decision: {trace['action'] or 'no action'}, {trace['reason']}, "
            f"confidence {trace['confidence']:.2f}",
            f"Slots: {json.dumps(trace['slots'], ensure_ascii=False)}",
        ]
        if trace.get("shape"):
            rooms = ", ".join(trace.get("rooms") or []) or "as above"
            lines.append(
                f"Status: {trace['shape']}, asked {trace.get('asked_state') or 'nothing'}"
                f", cue {trace.get('shape_cue') or 'none'}, rooms {rooms}"
            )
        if trace.get("follow_up") == "refers_back":
            names = trace.get("remembered_names") or trace.get("remembered") or []
            lines.append(f"Follow-up: refers back to {', '.join(names)}")
        elif trace.get("follow_up") == "same_again":
            lines.append(f'Follow-up: same again as "{trace.get("last_said", "")}"')
    for key, answer in response.answers.items():
        if isinstance(answer, ChoiceAnswer):
            ranked = sorted(answer.probabilities.items(), key=lambda kv: -kv[1])[:3]
            spread = ", ".join(f"{k} {p:.2f}" for k, p in ranked)
            lines.append(f"{key}: {answer.choice} {answer.confidence:.2f} ({spread})")
        elif isinstance(answer, NoulAnswer):
            lines.append(f"{key}: {answer.noul:.2f}")
        else:
            lines.append(f"{key}: {answer.score:.2f} {answer.confidence:.2f}")
    footer = (
        f"{response.model or 'unknown model'}, {trace['input_tokens']} input tokens, "
    )
    footer += f"{trace['latency_ms']:.0f} ms"
    if "exposed_entities" in trace:
        footer += f", {trace['exposed_entities']} entities"
    lines.append(footer)
    if steps := trace.get("steps"):
        lines.append(
            "Steps: " + ", ".join(f"{step} {ms:.0f} ms" for step, ms in steps.items())
        )
    return "\n".join(lines)

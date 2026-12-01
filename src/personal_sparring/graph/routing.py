"""Orchestrator routing (D1).

Rules 1-5 are a pure, deterministic function of the inbound turn and the user's
persisted state. Only free text that none of them claims (rule 6) is classified by the
LLM: low confidence or unusable output falls back to the personal node in general mode,
while a provider failure propagates so the runner answers with its fallback reply.
"""

from __future__ import annotations

import string
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from personal_sparring.domain.models import ConversationState
from personal_sparring.graph.prompts import INTENT_SYSTEM_PROMPT, fence_user_input
from personal_sparring.llm.base import LLMClient, LLMError, Message, complete_structured

CHRONICLE_CALLBACK_PREFIX = "chronicle:"


class Target(StrEnum):
    LABORAL = "laboral"
    PERSONAL = "personal"
    MEMORIA = "memoria"
    REMINDER = "reminder"
    REPLY = "reply"  # the orchestrator answers directly (help, unknown callback)
    CLASSIFY = "classify"  # rule 6: needs LLM intent classification


class Action(StrEnum):
    # memoria
    CHRONICLE_CALLBACK = "chronicle_callback"
    CHRONICLE_COMMAND = "chronicle_command"
    CHRONICLE_APPROVE = "chronicle_approve"
    CHRONICLE_DISCARD = "chronicle_discard"
    PROFILE = "profile"
    FRONTS = "fronts"
    PROFILE_UPDATE = "profile_update"
    STATUS_CHECK = "status_check"
    MEMORY_LIST = "memory_list"
    PENDING_LIST = "pending_list"
    PENDING_DONE = "pending_done"
    MEMORY_FORGET = "memory_forget"
    # reminder
    REMINDERS_COMMAND = "reminders_command"
    AWAITING_TIME = "awaiting_time"
    REMINDER_REQUEST = "reminder_request"
    CANCEL_REMINDER = "cancel_reminder"
    # personal
    START = "start"
    SKIP_ONBOARDING = "skip_onboarding"
    ONBOARDING = "onboarding"
    CASE_B = "case_b"
    GENERAL = "general"
    # laboral
    CASE_A = "case_a"
    # laboral or personal: the end-of-topic summary (the orchestrator picks the node)
    SUMMARY = "summary"
    # direct replies
    HELP = "help"
    UNKNOWN_CALLBACK = "unknown_callback"
    # rule 6
    CLASSIFY = "classify"


@dataclass(frozen=True)
class RouteDecision:
    target: Target
    action: Action


_COMMANDS: dict[str, RouteDecision] = {
    "/bitacora": RouteDecision(Target.MEMORIA, Action.CHRONICLE_COMMAND),
    "/recordatorios": RouteDecision(Target.REMINDER, Action.REMINDERS_COMMAND),
    "/cancelar": RouteDecision(Target.REMINDER, Action.CANCEL_REMINDER),
    "/perfil": RouteDecision(Target.MEMORIA, Action.PROFILE),
    "/frentes": RouteDecision(Target.MEMORIA, Action.FRONTS),
    "/estado": RouteDecision(Target.MEMORIA, Action.STATUS_CHECK),
    "/memoria": RouteDecision(Target.MEMORIA, Action.MEMORY_LIST),
    "/pendientes": RouteDecision(Target.MEMORIA, Action.PENDING_LIST),
    "/hecho": RouteDecision(Target.MEMORIA, Action.PENDING_DONE),
    "/olvidar": RouteDecision(Target.MEMORIA, Action.MEMORY_FORGET),
    "/resumen": RouteDecision(Target.LABORAL, Action.SUMMARY),
    "/ayuda": RouteDecision(Target.REPLY, Action.HELP),
    "/help": RouteDecision(Target.REPLY, Action.HELP),
    "/start": RouteDecision(Target.PERSONAL, Action.START),
}
_SKIP_COMMAND = "/saltar"

_YES_WORDS = frozenset({"guardar", "si", "ok", "vale"})
_NO_WORDS = frozenset({"descartar", "no"})

NEEDS_CLASSIFICATION = RouteDecision(Target.CLASSIFY, Action.CLASSIFY)


def fold(text: str) -> str:
    """Casefold and strip accents ("BITÁCORA" -> "bitacora")."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_word(text: str) -> str:
    """Fold and strip surrounding punctuation/whitespace ("Sí." -> "si")."""
    return fold(text).strip(string.whitespace + string.punctuation + "¡¿")


def parse_command(text: str) -> str | None:
    """Return the folded command (without any `@botname` suffix) or None."""
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    head = stripped.split(maxsplit=1)[0]
    return fold(head.split("@", 1)[0])


def route_turn(
    *,
    text: str,
    callback_data: str | None,
    state: ConversationState,
    has_awaiting_time_reminder: bool,
) -> RouteDecision:
    # Rule 1: inline-button callbacks.
    if callback_data:
        if callback_data.startswith(CHRONICLE_CALLBACK_PREFIX):
            return RouteDecision(Target.MEMORIA, Action.CHRONICLE_CALLBACK)
        return RouteDecision(Target.REPLY, Action.UNKNOWN_CALLBACK)

    # Rule 2: commands.
    command = parse_command(text)
    if command is not None:
        if command in _COMMANDS:
            return _COMMANDS[command]
        if command == _SKIP_COMMAND and state == ConversationState.ONBOARDING:
            return RouteDecision(Target.PERSONAL, Action.SKIP_ONBOARDING)

    # Rule 3: onboarding interview.
    if state == ConversationState.ONBOARDING:
        return RouteDecision(Target.PERSONAL, Action.ONBOARDING)

    # Rule 4: chronicle confirmation by text.
    if state == ConversationState.AWAITING_CHRONICLE:
        word = normalize_word(text)
        if word in _YES_WORDS:
            return RouteDecision(Target.MEMORIA, Action.CHRONICLE_APPROVE)
        if word in _NO_WORDS:
            return RouteDecision(Target.MEMORIA, Action.CHRONICLE_DISCARD)

    # Rule 5: a reminder is waiting for its date/time.
    if has_awaiting_time_reminder:
        return RouteDecision(Target.REMINDER, Action.AWAITING_TIME)

    # Rule 6 is resolved by the LLM classifier.
    return NEEDS_CLASSIFICATION


# ------------------------------------------------------------------- rule 6 (LLM)
MIN_CONFIDENCE = 0.5


class IntentClassification(BaseModel):
    intent: Literal["laboral", "personal", "memoria", "reminder", "general"]
    confidence: float = Field(ge=0.0, le=1.0)
    topic_closed: bool = False
    # The user asks for the summary / conclusions of the conversation so far.
    wants_summary: bool = False


_INTENT_DECISIONS: dict[str, RouteDecision] = {
    "laboral": RouteDecision(Target.LABORAL, Action.CASE_A),
    "personal": RouteDecision(Target.PERSONAL, Action.CASE_B),
    "memoria": RouteDecision(Target.MEMORIA, Action.PROFILE_UPDATE),
    "reminder": RouteDecision(Target.REMINDER, Action.REMINDER_REQUEST),
    "general": RouteDecision(Target.PERSONAL, Action.GENERAL),
}
FALLBACK_DECISION = RouteDecision(Target.PERSONAL, Action.GENERAL)


class _ProviderCallTracker:
    """Wraps the LLM client to tell provider/transport failures (raised by `complete`)
    apart from invalid structured output (raised later by `complete_structured`)."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm
        self.provider_failed = False

    def complete(self, messages: Sequence[Message], *, purpose: str) -> str:
        try:
            return self.llm.complete(messages, purpose=purpose)
        except LLMError:
            self.provider_failed = True
            raise


def structured_or_none[T: BaseModel](
    llm: LLMClient,
    messages: Sequence[Message],
    schema: type[T],
    *,
    purpose: str,
    attempts: int = 2,
) -> T | None:
    """`complete_structured`, but None when the model answered with unusable output.

    Provider failures (`LLMUnavailableError` or any `LLMError` raised by the call itself)
    propagate, so callers never make a second call to a provider that is down.
    """
    tracker = _ProviderCallTracker(llm)
    try:
        return complete_structured(tracker, messages, schema, purpose=purpose, attempts=attempts)
    except LLMError:
        if tracker.provider_failed:
            raise
        return None  # invalid structured output (after any repair attempt)


def classify_intent(llm: LLMClient, text: str) -> IntentClassification | None:
    """Classify free text; None when the model answered but its output was unusable.

    Provider failures propagate (see `structured_or_none`) so the runner answers with its
    fallback. Only the current message is sent: classification needs no profile data.
    """
    messages = [Message("system", INTENT_SYSTEM_PROMPT), Message("user", fence_user_input(text))]
    return structured_or_none(llm, messages, IntentClassification, purpose="intent")


def decision_from_intent(classification: IntentClassification | None) -> RouteDecision:
    if classification is None or classification.confidence < MIN_CONFIDENCE:
        return FALLBACK_DECISION
    return _INTENT_DECISIONS[classification.intent]

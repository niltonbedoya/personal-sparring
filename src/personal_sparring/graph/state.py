"""Graph state and dependencies.

The state only holds serializable per-turn data (it is checkpointed). Services such as the
LLM and the DB session factory are injected through `GraphDeps` closures, never via state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, TypedDict

from sqlmodel import Session

from personal_sparring.config import Settings
from personal_sparring.domain.clock import utcnow
from personal_sparring.llm.base import LLMClient


class TurnState(TypedDict, total=False):
    user_id: str
    chat_id: int
    text: str
    callback_data: str | None
    route: str  # next node chosen by the orchestrator ("end" when it answered itself)
    action: str  # routing.Action value: the mode the target node runs in
    intent: str | None  # LLM intent when free text was classified
    topic_closed: bool  # LLM signal that the topic is settled (used by Phase 5)
    summary: bool  # the turn answers with the end-of-topic summary (Case A/B blocks)
    needs_audit: bool  # True when the reply was produced by the LLM (and must be audited)
    reply_kind: str  # "case_a" | "case_b" | "general" for LLM replies (selects audit checks)
    structured: dict[str, Any] | None  # the specialist's structured answer (None if invalid)
    attempt: int  # specialist attempts made this turn (1 + retries)
    audit_reasons: list[str]  # reasons of the last rejection, fed back to the specialist
    audit_retry: bool  # the auditor sends the turn back to the specialist
    audit_degraded: bool  # the auditor LLM failed: deterministic checks only
    audit_verdict: str | None
    reply_node: str  # node that produced `reply` (set by the node instrumentation)
    reply: str
    buttons: list[dict[str, str]]


@dataclass(frozen=True)
class GraphDeps:
    llm: LLMClient
    session_factory: Callable[[], Session]
    settings: Settings
    clock: Callable[[], datetime] = utcnow  # injectable "now" (aware UTC)


FIXED_REPLY_SUFFIX = "/static"
RUNNER_NODE = "runner"  # fallback replies produced by the runner itself
# `ConversationLog.node` of user messages that answer the onboarding interview: profile
# answers, not conversation, so history never replays them (they reach the LLM only
# through the D2 whitelists once stored in the profile).
ONBOARDING_INPUT_NODE = "personal/onboarding"


@dataclass(frozen=True)
class TurnOutput:
    reply: str
    buttons: list[dict[str, str]]
    node: str = RUNNER_NODE  # graph node that produced the reply
    llm_generated: bool = False

    @property
    def log_node(self) -> str:
        """Value stored in `ConversationLog.node`: the bare node name only for LLM replies,
        so history can replay conversation turns and skip deterministic dumps."""
        return self.node if self.llm_generated else f"{self.node}{FIXED_REPLY_SUFFIX}"

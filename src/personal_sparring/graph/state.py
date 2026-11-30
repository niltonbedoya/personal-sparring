"""Graph state and dependencies.

The state only holds serializable per-turn data (it is checkpointed). Services such as the
LLM and the DB session factory are injected through `GraphDeps` closures, never via state.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict

from sqlmodel import Session

from personal_sparring.config import Settings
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
    needs_audit: bool  # True when the reply was produced by the LLM
    audit_verdict: str | None
    reply_node: str  # node that produced `reply` (set by the node instrumentation)
    reply: str
    buttons: list[dict[str, str]]


@dataclass(frozen=True)
class GraphDeps:
    llm: LLMClient
    session_factory: Callable[[], Session]
    settings: Settings


FIXED_REPLY_SUFFIX = "/static"
RUNNER_NODE = "runner"  # fallback replies produced by the runner itself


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

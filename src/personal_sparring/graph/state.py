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
    reply: str
    buttons: list[dict[str, str]]


@dataclass(frozen=True)
class GraphDeps:
    llm: LLMClient
    session_factory: Callable[[], Session]
    settings: Settings


@dataclass(frozen=True)
class TurnOutput:
    reply: str
    buttons: list[dict[str, str]]

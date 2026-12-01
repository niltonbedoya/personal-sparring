"""LangGraph StateGraph wiring and the runner used by the application layer."""

from __future__ import annotations

import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from personal_sparring.graph.nodes import (
    APPROVED,
    END_ROUTE,
    UNKNOWN_ACTION_REPLY,
    Nodes,
    instrumented,
)
from personal_sparring.graph.replies import TOPIC_CLOSED_SUGGESTION, TOPIC_SUGGESTION_SEPARATOR
from personal_sparring.graph.state import RUNNER_NODE, GraphDeps, TurnOutput, TurnState
from personal_sparring.llm.base import LLMUnavailableError
from personal_sparring.observability.logging import hash_user_id, log_event

logger = logging.getLogger("personal_sparring.graph")

__all__ = [
    "FALLBACK_REPLY",
    "NOT_CONFIGURED_REPLY",
    "UNKNOWN_ACTION_REPLY",
    "GraphRunner",
    "build_graph",
    "make_checkpointer",
]

NOT_CONFIGURED_REPLY = (
    "⚙️ El modelo de IA no está configurado todavía. Revisa LLM_PROVIDER y su API key."
)
FALLBACK_REPLY = (
    "⚠️ No he podido procesar tu mensaje ahora mismo. Inténtalo de nuevo en unos minutos."
)

SPECIALISTS = ("laboral", "personal", "memoria", "reminder")
AUDITED_SPECIALISTS = ("laboral", "personal")  # the only nodes that produce LLM replies


def make_checkpointer(spec: str) -> BaseCheckpointSaver:
    """`"memory"` for tests; otherwise a path to a local SQLite checkpoint file."""
    if spec == "memory":
        return InMemorySaver()
    Path(spec).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(spec, check_same_thread=False))


def _after_specialist(state: TurnState) -> str:
    # Every LLM-produced reply passes through the auditor; deterministic ones end here.
    return "auditor" if state.get("needs_audit") else END_ROUTE


def _after_audit(state: TurnState) -> str:
    # A rejected draft goes back to the specialist that wrote it (max 2 retries, D5).
    return state["route"] if state.get("audit_retry") else END_ROUTE


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver) -> Any:
    """Exactly six nodes (S11): orquestador -> specialist -> (auditor -> specialist)* -> END."""
    nodes = Nodes(deps)
    graph = StateGraph(TurnState)
    for name in ("orquestador", *SPECIALISTS, "auditor"):
        graph.add_node(name, instrumented(name, getattr(nodes, name)))

    graph.add_edge(START, "orquestador")
    graph.add_conditional_edges(
        "orquestador",
        lambda s: s["route"],
        {**{name: name for name in SPECIALISTS}, END_ROUTE: END},
    )
    for name in SPECIALISTS:
        graph.add_conditional_edges(name, _after_specialist, {"auditor": "auditor", END_ROUTE: END})
    graph.add_conditional_edges(
        "auditor",
        _after_audit,
        {**{name: name for name in AUDITED_SPECIALISTS}, END_ROUTE: END},
    )
    return graph.compile(checkpointer=checkpointer)


def with_topic_suggestion(result: TurnState) -> str:
    """D6: when the classifier saw the topic closed, an approved LLM reply gets the fixed
    `/bitacora` suggestion appended here, after the audit (the auditor never sees it).
    It only suggests: nothing is drafted, proposed or saved."""
    reply = result["reply"]
    approved = result.get("needs_audit") and result.get("audit_verdict") == APPROVED
    if result.get("topic_closed") and approved:
        return f"{reply}{TOPIC_SUGGESTION_SEPARATOR}{TOPIC_CLOSED_SUGGESTION}"
    return reply


class GraphRunner:
    def __init__(self, compiled_graph: Any) -> None:
        self.graph = compiled_graph

    def run(
        self, *, user_id: str, chat_id: int, text: str, callback_data: str | None = None
    ) -> TurnOutput:
        started = time.perf_counter()
        fresh: TurnState = {
            "user_id": user_id,
            "chat_id": chat_id,
            "text": text,
            "callback_data": callback_data,
            "route": "",
            "action": "",
            "intent": None,
            "topic_closed": False,
            "summary": False,
            "needs_audit": False,
            "reply_kind": "",
            "structured": None,
            "attempt": 0,
            "audit_reasons": [],
            "audit_retry": False,
            "audit_degraded": False,
            "audit_verdict": None,
            "reply": "",
            "buttons": [],
        }
        outcome = "ok"
        try:
            # State is fully reset each turn, so older checkpoints are never needed:
            # drop them to bound growth and keep raw text out of long-term storage.
            self.graph.checkpointer.delete_thread(user_id)
            result = self.graph.invoke(fresh, config={"configurable": {"thread_id": user_id}})
            if result.get("reply"):
                output = TurnOutput(
                    reply=with_topic_suggestion(result),
                    buttons=result.get("buttons") or [],
                    node=result.get("reply_node") or RUNNER_NODE,
                    llm_generated=bool(result.get("needs_audit")),
                )
            else:
                output = TurnOutput(reply=FALLBACK_REPLY, buttons=[])
        except LLMUnavailableError:
            outcome, output = "llm_unavailable", TurnOutput(reply=NOT_CONFIGURED_REPLY, buttons=[])
        except Exception as exc:  # noqa: BLE001 - never crash the turn; log type only
            outcome = f"error:{type(exc).__name__}"
            output = TurnOutput(reply=FALLBACK_REPLY, buttons=[])
        log_event(
            logger,
            "graph.turn",
            user=hash_user_id(user_id),
            outcome=outcome,
            duration_ms=round((time.perf_counter() - started) * 1000),
            text_len=len(text),
        )
        return output

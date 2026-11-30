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

from personal_sparring.graph.prompts import SKELETON_SYSTEM_PROMPT, fence_user_input
from personal_sparring.graph.state import GraphDeps, TurnOutput, TurnState
from personal_sparring.llm.base import LLMUnavailableError, Message
from personal_sparring.observability.logging import hash_user_id, log_event

logger = logging.getLogger("personal_sparring.graph")

NOT_CONFIGURED_REPLY = (
    "⚙️ El modelo de IA no está configurado todavía. Revisa LLM_PROVIDER y su API key."
)
FALLBACK_REPLY = (
    "⚠️ No he podido procesar tu mensaje ahora mismo. Inténtalo de nuevo en unos minutos."
)
UNKNOWN_ACTION_REPLY = "No reconozco esa acción. Escríbeme lo que necesites."


def make_checkpointer(spec: str) -> BaseCheckpointSaver:
    """`"memory"` for tests; otherwise a path to a local SQLite checkpoint file."""
    if spec == "memory":
        return InMemorySaver()
    Path(spec).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(spec, check_same_thread=False))


def build_graph(deps: GraphDeps, checkpointer: BaseCheckpointSaver) -> Any:
    def orquestador(state: TurnState) -> TurnState:
        if state.get("callback_data"):
            return {"route": "done", "reply": UNKNOWN_ACTION_REPLY}
        return {"route": "personal"}

    def personal(state: TurnState) -> TurnState:
        messages = [
            Message("system", SKELETON_SYSTEM_PROMPT),
            Message("user", fence_user_input(state.get("text", ""))),
        ]
        return {"reply": deps.llm.complete(messages, purpose="personal")}

    graph = StateGraph(TurnState)
    graph.add_node("orquestador", orquestador)
    graph.add_node("personal", personal)
    graph.add_edge(START, "orquestador")
    graph.add_conditional_edges(
        "orquestador", lambda s: s["route"], {"personal": "personal", "done": END}
    )
    graph.add_edge("personal", END)
    return graph.compile(checkpointer=checkpointer)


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
            "reply": "",
            "buttons": [],
        }
        outcome = "ok"
        try:
            # State is fully reset each turn, so older checkpoints are never needed:
            # drop them to bound growth and keep raw text out of long-term storage.
            self.graph.checkpointer.delete_thread(user_id)
            result = self.graph.invoke(fresh, config={"configurable": {"thread_id": user_id}})
            reply = result.get("reply") or FALLBACK_REPLY
            buttons = result.get("buttons") or []
        except LLMUnavailableError:
            outcome, reply, buttons = "llm_unavailable", NOT_CONFIGURED_REPLY, []
        except Exception as exc:  # noqa: BLE001 - never crash the turn; log type only
            outcome, reply, buttons = f"error:{type(exc).__name__}", FALLBACK_REPLY, []
        log_event(
            logger,
            "graph.turn",
            user=hash_user_id(user_id),
            outcome=outcome,
            duration_ms=round((time.perf_counter() - started) * 1000),
            text_len=len(text),
        )
        return TurnOutput(reply=reply, buttons=buttons)

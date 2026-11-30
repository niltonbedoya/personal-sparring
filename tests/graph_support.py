"""Shared helpers for graph tests: a runner harness, log capture and scripted LLM payloads.

Synthetic personas only.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlmodel import Session

from personal_sparring.domain.models import ConversationState
from personal_sparring.graph.builder import GraphRunner, build_graph, make_checkpointer
from personal_sparring.graph.state import GraphDeps
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory


class Harness:
    def __init__(self, engine, settings, llm, clock=None) -> None:
        self.engine = engine
        self.llm = llm
        extra = {"clock": clock} if clock is not None else {}
        deps = GraphDeps(
            llm=llm, session_factory=lambda: Session(engine), settings=settings, **extra
        )
        self.runner = GraphRunner(build_graph(deps, make_checkpointer("memory")))

    def user(self, chat_id: int = 1001, state: ConversationState = ConversationState.ACTIVE) -> str:
        with Session(self.engine) as session:
            user = UserDirectory(session).create_for_chat(chat_id, timezone="Europe/Madrid")
            TenantRepository(session, user.id).set_state(state)
            return user.id

    def repo(self, session: Session, user_id: str) -> TenantRepository:
        return TenantRepository(session, user_id)

    def turn(self, user_id: str, text: str = "", callback_data: str | None = None):
        return self.runner.run(
            user_id=user_id, chat_id=1001, text=text, callback_data=callback_data
        )

    def state_of(self, user_id: str) -> ConversationState:
        with Session(self.engine) as session:
            return self.repo(session, user_id).get_user().state


class ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def events(records, name: str) -> list[dict]:
    return [r.fields for r in records if getattr(r, "event", None) == name]


def node_events(records) -> list[dict]:
    return events(records, "graph.node")


def prompt(call) -> str:
    return "\n".join(m.content for m in call.messages)


# ------------------------------------------------------------------ scripted payloads
def intent(name: str, confidence: float = 0.9, topic_closed: bool = False) -> str:
    return json.dumps({"intent": name, "confidence": confidence, "topic_closed": topic_closed})


def case_a(**overrides: Any) -> str:
    data: dict[str, Any] = {
        "destilado": "Quieres sumar un cliente sin soltar nada.",
        "chequeo_carga": "Ya cargas con FRONT-MARK en peso alto.",
        "frentes_referenciados": ["FRONT-MARK"],
        "sesgos_detectados": ["BIAS-MARK"],
        "preguntas_filtro": ["¿Qué dejas de hacer?", "¿Qué validas antes?", "¿Y si dices no?"],
        "siguiente_paso": "Pide una semana para responder.",
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


def case_b(**overrides: Any) -> str:
    data: dict[str, Any] = {
        "hechos": "Tu hermano no vino a la cena.",
        "interpretaciones": "Crees que no le importas.",
        "perspectiva_otro": "Quizá tuvo un imprevisto.",
        "sesgo_respuesta": "Tiendes a callar y acumular.",
        "necesidad_real": "Sentirte tenido en cuenta.",
        "respuesta_serena": "Pregúntale qué pasó, sin reproche.",
        "limite_sano": "Avisar con antelación si no viene.",
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


def approved() -> str:
    return json.dumps({"verdict": "APPROVED", "reasons": []})


def rejected(*reasons: str) -> str:
    return json.dumps({"verdict": "REJECTED", "reasons": list(reasons)}, ensure_ascii=False)


def chronicle_draft(**overrides: Any) -> str:
    data: dict[str, Any] = {
        "category": "decisiones_clave",
        "title": "TITLE-MARK",
        "summary": "SUMMARY-MARK",
        "learning": "LEARNING-MARK",
        "criterion": "CRITERION-MARK",
        "person": None,
    }
    data.update(overrides)
    return json.dumps(data, ensure_ascii=False)


def reminder_extraction(
    task: str = "llamar a Ana",
    due_local: str | None = None,
    *,
    has_time: bool | None = None,
    notify_local: str | None = None,
    notify_offset_minutes: int | None = None,
    new_task: bool | None = None,
) -> str:
    data: dict[str, Any] = {
        "task": task,
        "due_local": due_local,
        "has_time": has_time if has_time is not None else bool(due_local and "T" in due_local),
        "notify_local": notify_local,
        "notify_offset_minutes": notify_offset_minutes,
    }
    if new_task is not None:
        data["new_task"] = new_task
    return json.dumps(data, ensure_ascii=False)


def profile_update(*changes: dict[str, Any]) -> str:
    return json.dumps({"changes": list(changes)}, ensure_ascii=False)

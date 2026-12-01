"""S16: the sparring knows which projects already work, asks about unknown or stale
statuses (/estado) and, when a new project is added, asks whether another one was
finished first. Synthetic personas only."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlmodel import Session

from personal_sparring.domain.models import FrontWeight
from personal_sparring.graph.prompts import (
    AUDITOR_SYSTEM_PROMPT,
    LABORAL_CONVERSATION_PROMPT,
    LABORAL_SYSTEM_PROMPT,
)
from personal_sparring.graph.replies import (
    NO_FRONTS_STATUS_REPLY,
    STATUS_CHECK_FOOTER,
    in_development,
    is_running,
)
from tests.graph_support import intent, profile_update

NOW = datetime(2026, 12, 1, 18, 0, tzinfo=UTC)


def clock() -> datetime:
    return NOW


def seed_fronts(h, user_id: str) -> None:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.upsert_front("Alfa", weight=FrontWeight.HIGH, status="en producción")
        repo.upsert_front("Beta", weight=FrontWeight.MEDIUM, status="en desarrollo")
        repo.upsert_front("Gamma", weight=FrontWeight.LOW, status="")
        repo.upsert_front("Delta", weight=FrontWeight.RELEASED, status="cerrado")


def age_front(h, user_id: str, name: str, days: int) -> None:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        front = repo.find_front(name)
        front.updated_at = NOW - timedelta(days=days)
        session.add(front)
        session.commit()


def set_all_updated_now(h, user_id: str) -> None:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        for front in repo.list_fronts():
            front.updated_at = NOW
            session.add(front)
        session.commit()


def line_of(reply: str, name: str) -> str:
    return next(line for line in reply.splitlines() if f" {name} — " in line)


# ------------------------------------------------------------------------ /estado
def test_estado_without_fronts_asks_for_the_projects(make):
    h = make({}, clock=clock)
    out = h.turn(h.user(), "/estado")
    assert out.reply == NO_FRONTS_STATUS_REPLY
    assert h.llm.calls == []


def test_estado_lists_open_fronts_and_marks_what_it_does_not_know(make):
    h = make({}, clock=clock)
    user_id = h.user()
    seed_fronts(h, user_id)
    set_all_updated_now(h, user_id)
    out = h.turn(user_id, "/estado")
    assert line_of(out.reply, "Alfa").startswith("✅")  # already working
    assert line_of(out.reply, "Beta").startswith("🔧")  # known, still in development
    assert line_of(out.reply, "Gamma").startswith("❓")  # no status
    assert "sin estado" in line_of(out.reply, "Gamma")
    assert "actualizado hoy" in line_of(out.reply, "Beta")
    assert "Delta" not in out.reply  # released fronts are not asked about
    assert out.reply.endswith(STATUS_CHECK_FOOTER)
    assert h.llm.calls == []
    assert out.llm_generated is False


def test_estado_marks_a_stale_status_as_unknown(make):
    h = make({}, clock=clock)
    user_id = h.user()
    seed_fronts(h, user_id)
    set_all_updated_now(h, user_id)
    age_front(h, user_id, "Beta", 30)
    out = h.turn(user_id, "/estado")
    assert line_of(out.reply, "Beta").startswith("❓")
    assert "hace 30 días" in line_of(out.reply, "Beta")


# --------------------------------------------------------------- new project check
def add_turn(make, *changes):
    h = make({"intent": [intent("memoria")], "memoria": [profile_update(*changes)]})
    user_id = h.user()
    seed_fronts(h, user_id)
    return h.turn(user_id, "empiezo un proyecto nuevo")


def test_adding_a_project_asks_whether_one_in_development_was_finished(make):
    out = add_turn(make, {"action": "add", "name": "Epsilon", "status": "idea"})
    assert "Nuevo frente: Epsilon" in out.reply
    assert "¿has terminado o puesto en marcha alguno de estos?" in out.reply
    question = next(line for line in out.reply.splitlines() if line.startswith("🤔"))
    assert "«Epsilon»" in question
    assert "Beta" in question and "Gamma" in question
    assert "Alfa" not in question  # already in production
    assert "Delta" not in question  # released


def test_no_question_when_nothing_else_is_in_development(make):
    h = make(
        {
            "intent": [intent("memoria")],
            "memoria": [profile_update({"action": "add", "name": "Epsilon"})],
        }
    )
    user_id = h.user()
    with Session(h.engine) as session:
        h.repo(session, user_id).upsert_front("Alfa", weight=FrontWeight.HIGH, status="funcionando")
    out = h.turn(user_id, "empiezo un proyecto nuevo")
    assert "Nuevo frente: Epsilon" in out.reply
    assert "🤔" not in out.reply


def test_updating_an_existing_project_never_asks(make):
    out = add_turn(make, {"action": "change", "name": "Beta", "status": "en producción"})
    assert "🤔" not in out.reply


# ------------------------------------------------------------------ helpers & prompts
def test_running_statuses_are_recognised_in_spanish_and_english(make):
    from personal_sparring.domain.models import ActiveFront

    def front(status: str, weight=FrontWeight.MEDIUM) -> ActiveFront:
        return ActiveFront(user_id="u", name="x", name_key="x", status=status, weight=weight)

    for status in ("En producción", "funcionando bien", "ya en uso", "Terminado", "live"):
        assert is_running(front(status)), status
    for status in ("en desarrollo", "pausado", "idea", ""):
        assert not is_running(front(status)), status
    fronts = [front("en desarrollo"), front("en producción"), front("x", FrontWeight.RELEASED)]
    assert in_development(fronts) == [fronts[0]]


def test_prompts_treat_working_projects_as_achievements_and_bias_as_evidence_only():
    for system in (LABORAL_SYSTEM_PROMPT, LABORAL_CONVERSATION_PROMPT):
        assert "achievements, not load" in system
        assert "clearly shows it" in system
    assert "days_since_update" in LABORAL_CONVERSATION_PROMPT
    assert "finished or released" in LABORAL_CONVERSATION_PROMPT
    assert "never reject a draft for it" in AUDITOR_SYSTEM_PROMPT

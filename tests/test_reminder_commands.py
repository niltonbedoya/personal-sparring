"""S9 / D7: `/recordatorios` lists pending reminders, `/cancelar <n>` cancels one.

Both are deterministic (no LLM). Synthetic personas only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import Session

from personal_sparring.domain.models import ConversationState, ReminderStatus
from personal_sparring.graph.replies import (
    HELP_REPLY,
    REMINDER_CANCEL_NOT_FOUND_REPLY,
    REMINDER_CANCEL_USAGE_REPLY,
    REMINDER_CANCELLED,
    REMINDER_DROPPED,
    REMINDERS_EMPTY_REPLY,
)
from personal_sparring.graph.routing import Action, RouteDecision, Target, route_turn
from tests.graph_support import node_events

NOW = datetime(2026, 11, 30, 10, 0, tzinfo=UTC)


def harness(make):
    h = make(clock=lambda: NOW)
    return h, h.user()


def add(h, user_id, task, due, *, notify=None, status=ReminderStatus.PENDING):
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        reminder = repo.create_reminder(
            task=task,
            due_at=due,
            notify_at=notify or (due - timedelta(hours=1) if due else None),
            status=status,
        )
        return reminder.id


def statuses(h, user_id):
    with Session(h.engine) as session:
        return {r.task: r.status for r in h.repo(session, user_id).list_reminders()}


# ---------------------------------------------------------------------- /recordatorios
def test_empty_list(make, graph_logs):
    h, user_id = harness(make)
    out = h.turn(user_id, "/recordatorios")
    assert out.reply == REMINDERS_EMPTY_REPLY
    assert out.log_node == "reminder/static"
    assert h.llm.calls == []
    assert [e["node"] for e in node_events(graph_logs)] == ["orquestador", "reminder"]


def test_list_shows_only_pending_reminders_in_due_order_and_local_time(make):
    h, user_id = harness(make)
    add(h, user_id, "segundo", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    add(h, user_id, "primero", datetime(2026, 12, 1, 8, 5, tzinfo=UTC))
    add(h, user_id, "año nuevo", datetime(2027, 1, 1, 11, 0, tzinfo=UTC))
    add(h, user_id, "enviado", datetime(2026, 12, 2, 9, 0, tzinfo=UTC), status=ReminderStatus.SENT)
    add(
        h, user_id, "fallido", datetime(2026, 12, 2, 9, 0, tzinfo=UTC), status=ReminderStatus.FAILED
    )
    add(
        h,
        user_id,
        "cancelado",
        datetime(2026, 12, 2, 9, 0, tzinfo=UTC),
        status=ReminderStatus.CANCELLED,
    )
    add(h, user_id, "sin hora", None, status=ReminderStatus.AWAITING_TIME)
    other = h.user(chat_id=1002)
    add(h, other, "AJENO", datetime(2026, 12, 1, 9, 0, tzinfo=UTC))

    out = h.turn(user_id, "/recordatorios")
    assert out.reply == "\n".join(
        [
            "⏰ Tus recordatorios pendientes:",
            "1. «primero» — martes 1 de diciembre a las 09:05 "
            "(aviso: martes 1 de diciembre a las 08:05)",
            "2. «segundo» — domingo 6 de diciembre a las 18:00 "
            "(aviso: domingo 6 de diciembre a las 17:00)",
            "3. «año nuevo» — viernes 1 de enero de 2027 a las 12:00 "
            "(aviso: viernes 1 de enero de 2027 a las 11:00)",
            "",
            "Para cancelar uno: /cancelar <número>",
        ]
    )
    assert h.llm.calls == []


def test_list_uses_the_users_timezone(make):
    h, user_id = harness(make)
    with Session(h.engine) as session:
        user = h.repo(session, user_id).get_user()
        user.timezone = "America/Bogota"
        session.add(user)
        session.commit()
    add(h, user_id, "llamar", datetime(2026, 12, 6, 23, 0, tzinfo=UTC))
    assert "domingo 6 de diciembre a las 18:00" in h.turn(user_id, "/recordatorios").reply


def test_long_lists_are_capped(make):
    h, user_id = harness(make)
    for index in range(20):
        add(
            h,
            user_id,
            f"tarea {index:02d}",
            datetime(2026, 12, 1, 9, 0, tzinfo=UTC) + timedelta(hours=index),
        )
    reply = h.turn(user_id, "/recordatorios").reply
    assert "15. «tarea 14»" in reply
    assert "tarea 15" not in reply
    assert "… y 5 más" in reply


# --------------------------------------------------------------------------- /cancelar
def test_cancel_by_number_cancels_only_that_reminder(make):
    h, user_id = harness(make)
    add(h, user_id, "segundo", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    add(h, user_id, "primero", datetime(2026, 12, 1, 8, 5, tzinfo=UTC))
    out = h.turn(user_id, "/cancelar 2")
    assert out.reply == REMINDER_CANCELLED.format(task="segundo")
    assert h.llm.calls == []
    assert statuses(h, user_id) == {
        "segundo": ReminderStatus.CANCELLED,
        "primero": ReminderStatus.PENDING,
    }


@pytest.mark.parametrize("text", ["/cancelar 3", "/cancelar 0", "/cancelar@SparringBot 9"])
def test_cancel_out_of_range_changes_nothing(make, text):
    h, user_id = harness(make)
    add(h, user_id, "uno", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    add(h, user_id, "dos", datetime(2026, 12, 7, 17, 0, tzinfo=UTC))
    assert h.turn(user_id, text).reply == REMINDER_CANCEL_NOT_FOUND_REPLY
    assert set(statuses(h, user_id).values()) == {ReminderStatus.PENDING}


@pytest.mark.parametrize("text", ["/cancelar", "/cancelar uno", "/cancelar -1"])
def test_cancel_without_a_number_shows_usage(make, text):
    h, user_id = harness(make)
    add(h, user_id, "uno", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    assert h.turn(user_id, text).reply == REMINDER_CANCEL_USAGE_REPLY
    assert statuses(h, user_id) == {"uno": ReminderStatus.PENDING}


def test_cancel_without_number_drops_the_reminder_awaiting_its_time(make):
    h, user_id = harness(make)
    add(h, user_id, "sin hora", None, status=ReminderStatus.AWAITING_TIME)
    add(h, user_id, "uno", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    out = h.turn(user_id, "/cancelar")
    assert out.reply == REMINDER_DROPPED.format(task="sin hora")
    assert h.llm.calls == []
    assert statuses(h, user_id) == {
        "sin hora": ReminderStatus.CANCELLED,
        "uno": ReminderStatus.PENDING,
    }


def test_cancel_is_conditional_and_tenant_scoped(make):
    h, user_id = harness(make)
    other = h.user(chat_id=1002)
    sent = add(
        h, user_id, "enviado", datetime(2026, 12, 6, 17, 0, tzinfo=UTC), status=ReminderStatus.SENT
    )
    foreign = add(h, other, "ajeno", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        assert repo.cancel_reminder(sent) is False
        assert repo.cancel_reminder(foreign) is False
    assert statuses(h, user_id) == {"enviado": ReminderStatus.SENT}
    assert statuses(h, other) == {"ajeno": ReminderStatus.PENDING}


def test_cancel_command_routes_deterministically():
    decision = route_turn(
        text="/cancelar 2",
        callback_data=None,
        state=ConversationState.ACTIVE,
        has_awaiting_time_reminder=True,
    )
    assert decision == RouteDecision(Target.REMINDER, Action.CANCEL_REMINDER)


def test_help_lists_the_cancel_command():
    assert "/cancelar" in HELP_REPLY

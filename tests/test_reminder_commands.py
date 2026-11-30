"""S9 / D7: `/recordatorios` lists pending reminders with a short stable code and
`/cancelar <código>` cancels one (L16: codes instead of positions, in-flight guard).

Both are deterministic (no LLM). Synthetic personas only.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import Session

from personal_sparring.domain.models import ConversationState, Reminder, ReminderStatus
from personal_sparring.graph.replies import (
    HELP_REPLY,
    REMINDER_CANCEL_AMBIGUOUS_REPLY,
    REMINDER_CANCEL_IN_FLIGHT_REPLY,
    REMINDER_CANCEL_NOT_FOUND_REPLY,
    REMINDER_CANCEL_USAGE_REPLY,
    REMINDER_CANCELLED,
    REMINDER_DROPPED,
    REMINDERS_EMPTY_REPLY,
)
from personal_sparring.graph.routing import Action, RouteDecision, Target, route_turn
from personal_sparring.persistence.repositories import CancelOutcome
from tests.graph_support import node_events

NOW = datetime(2026, 11, 30, 10, 0, tzinfo=UTC)


def harness(make, now: datetime = NOW):
    h = make(clock=lambda: now)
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


def add_with_id(h, user_id, reminder_id, task):
    with Session(h.engine) as session:
        session.add(
            Reminder(
                id=reminder_id,
                user_id=user_id,
                task=task,
                due_at=datetime(2026, 12, 6, 17, 0, tzinfo=UTC),
                notify_at=datetime(2026, 12, 6, 16, 0, tzinfo=UTC),
            )
        )
        session.commit()
    return reminder_id


def statuses(h, user_id):
    with Session(h.engine) as session:
        return {r.task: r.status for r in h.repo(session, user_id).list_reminders()}


def code(reminder_id: str) -> str:
    return reminder_id[:6]


# ---------------------------------------------------------------------- /recordatorios
def test_empty_list(make, graph_logs):
    h, user_id = harness(make)
    out = h.turn(user_id, "/recordatorios")
    assert out.reply == REMINDERS_EMPTY_REPLY
    assert out.log_node == "reminder/static"
    assert h.llm.calls == []
    assert [e["node"] for e in node_events(graph_logs)] == ["orquestador", "reminder"]


def test_list_shows_pending_reminders_with_their_code_in_due_order_and_local_time(make):
    h, user_id = harness(make)
    second = add(h, user_id, "segundo", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    first = add(h, user_id, "primero", datetime(2026, 12, 1, 8, 5, tzinfo=UTC))
    third = add(h, user_id, "año nuevo", datetime(2027, 1, 1, 11, 0, tzinfo=UTC))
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
            f"• [{code(first)}] «primero» — martes 1 de diciembre a las 09:05 "
            "(aviso: martes 1 de diciembre a las 08:05)",
            f"• [{code(second)}] «segundo» — domingo 6 de diciembre a las 18:00 "
            "(aviso: domingo 6 de diciembre a las 17:00)",
            f"• [{code(third)}] «año nuevo» — viernes 1 de enero de 2027 a las 12:00 "
            "(aviso: viernes 1 de enero de 2027 a las 11:00)",
            "",
            f"Para cancelar uno: /cancelar <código> (por ejemplo /cancelar {code(first)})",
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


def test_long_lists_are_capped_and_long_tasks_shortened(make):
    h, user_id = harness(make)
    start = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    for index in range(25):
        add(h, user_id, f"tarea {index:02d} " + "x" * 100, start + timedelta(hours=index))
    reply = h.turn(user_id, "/recordatorios").reply
    assert "tarea 19" in reply
    assert "tarea 20" not in reply
    assert "… y 5 más" in reply
    assert "x" * 61 not in reply
    assert len(reply) <= 4096


# --------------------------------------------------------------------------- /cancelar
def test_cancel_by_code_cancels_only_that_reminder(make):
    h, user_id = harness(make)
    second = add(h, user_id, "segundo", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    add(h, user_id, "primero", datetime(2026, 12, 1, 8, 5, tzinfo=UTC))
    out = h.turn(user_id, f"/cancelar {code(second)}")
    assert out.reply == REMINDER_CANCELLED.format(task="segundo")
    assert h.llm.calls == []
    assert statuses(h, user_id) == {
        "segundo": ReminderStatus.CANCELLED,
        "primero": ReminderStatus.PENDING,
    }


def test_codes_are_stable_when_an_earlier_reminder_is_sent(make):
    h, user_id = harness(make)
    first = add(h, user_id, "primero", datetime(2026, 12, 1, 8, 5, tzinfo=UTC))
    second = add(h, user_id, "segundo", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    h.turn(user_id, "/recordatorios")
    with Session(h.engine) as session:  # the dispatcher delivers the first one meanwhile
        reminder = h.repo(session, user_id).get_reminder(first)
        reminder.status = ReminderStatus.SENT
        h.repo(session, user_id).save_reminder(reminder)
    assert h.turn(user_id, f"/cancelar {code(second)}").reply == REMINDER_CANCELLED.format(
        task="segundo"
    )
    assert statuses(h, user_id) == {
        "primero": ReminderStatus.SENT,
        "segundo": ReminderStatus.CANCELLED,
    }


@pytest.mark.parametrize(
    "value_of", [lambda i: i[:6].upper(), lambda i: i[:4], lambda i: i], ids=["upper", "4", "full"]
)
def test_code_accepts_uppercase_a_shorter_prefix_or_the_full_id(make, value_of):
    h, user_id = harness(make)
    reminder_id = add(h, user_id, "uno", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    value = value_of(reminder_id)
    assert h.turn(user_id, f"/cancelar {value}").reply == REMINDER_CANCELLED.format(task="uno")


def test_unknown_code_changes_nothing(make):
    h, user_id = harness(make)
    add_with_id(h, user_id, "a" * 32, "uno")
    assert h.turn(user_id, "/cancelar bbbbbb").reply == REMINDER_CANCEL_NOT_FOUND_REPLY
    assert statuses(h, user_id) == {"uno": ReminderStatus.PENDING}


def test_another_users_code_is_not_found_and_their_reminder_untouched(make):
    h, user_id = harness(make)
    other = h.user(chat_id=1002)
    foreign = add(h, other, "ajeno", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    assert h.turn(user_id, f"/cancelar {code(foreign)}").reply == REMINDER_CANCEL_NOT_FOUND_REPLY
    assert statuses(h, other) == {"ajeno": ReminderStatus.PENDING}


def test_ambiguous_prefix_changes_nothing_and_a_longer_one_works(make):
    h, user_id = harness(make)
    add_with_id(h, user_id, "abcd12" + "0" * 26, "uno")
    add_with_id(h, user_id, "abcd12" + "1" * 26, "dos")
    assert h.turn(user_id, "/cancelar abcd12").reply == REMINDER_CANCEL_AMBIGUOUS_REPLY
    assert set(statuses(h, user_id).values()) == {ReminderStatus.PENDING}
    assert h.turn(user_id, "/cancelar abcd121").reply == REMINDER_CANCELLED.format(task="dos")
    assert statuses(h, user_id) == {"uno": ReminderStatus.PENDING, "dos": ReminderStatus.CANCELLED}


def test_already_sent_reminder_is_not_found(make):
    h, user_id = harness(make)
    sent = add(h, user_id, "enviado", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    with Session(h.engine) as session:
        reminder = h.repo(session, user_id).get_reminder(sent)
        reminder.status = ReminderStatus.SENT
        h.repo(session, user_id).save_reminder(reminder)
    assert h.turn(user_id, f"/cancelar {code(sent)}").reply == REMINDER_CANCEL_NOT_FOUND_REPLY
    assert statuses(h, user_id) == {"enviado": ReminderStatus.SENT}


@pytest.mark.parametrize("text", ["/cancelar", "/cancelar 2", "/cancelar uno", "/cancelar zzzzzz"])
def test_cancel_without_a_valid_code_shows_usage(make, text):
    h, user_id = harness(make)
    add(h, user_id, "uno", datetime(2026, 12, 6, 17, 0, tzinfo=UTC))
    assert h.turn(user_id, text).reply == REMINDER_CANCEL_USAGE_REPLY
    assert statuses(h, user_id) == {"uno": ReminderStatus.PENDING}


def test_cancel_without_code_drops_the_reminder_awaiting_its_time(make):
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


# ------------------------------------------------------------- in-flight deliveries
def claim(h, user_id, reminder_id, lease_until):
    with Session(h.engine) as session:
        assert h.repo(session, user_id).claim_reminder(
            reminder_id, attempts=0, lease_until=lease_until
        )


def test_a_reminder_being_delivered_cannot_be_cancelled(make):
    h, user_id = harness(make)
    reminder_id = add(h, user_id, "uno", NOW + timedelta(minutes=30), notify=NOW)
    claim(h, user_id, reminder_id, NOW + timedelta(minutes=5))
    out = h.turn(user_id, f"/cancelar {code(reminder_id)}")
    assert out.reply == REMINDER_CANCEL_IN_FLIGHT_REPLY
    assert "ya se está enviando" in out.reply
    with Session(h.engine) as session:
        stored = h.repo(session, user_id).get_reminder(reminder_id)
    assert (stored.status, stored.attempts) == (ReminderStatus.PENDING, 1)


def test_an_expired_claim_can_be_cancelled(make):
    h, user_id = harness(make, now=NOW + timedelta(minutes=6))
    reminder_id = add(h, user_id, "uno", NOW + timedelta(minutes=30), notify=NOW)
    claim(h, user_id, reminder_id, NOW + timedelta(minutes=5))  # the process died
    out = h.turn(user_id, f"/cancelar {code(reminder_id)}")
    assert out.reply == REMINDER_CANCELLED.format(task="uno")
    assert statuses(h, user_id) == {"uno": ReminderStatus.CANCELLED}


def test_a_reminder_backing_off_after_a_failure_can_be_cancelled(make):
    h, user_id = harness(make)
    reminder_id = add(h, user_id, "uno", NOW + timedelta(minutes=30), notify=NOW)
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        assert repo.claim_reminder(reminder_id, attempts=0, lease_until=NOW + timedelta(minutes=5))
        assert repo.mark_reminder_failed(
            reminder_id, attempts=1, error="DeliveryError", retry_at=NOW + timedelta(minutes=1)
        )
    assert h.turn(user_id, f"/cancelar {code(reminder_id)}").reply == REMINDER_CANCELLED.format(
        task="uno"
    )


def test_cancel_reminder_reports_its_outcome_and_is_tenant_scoped(make):
    h, user_id = harness(make)
    other = h.user(chat_id=1002)
    sent = add(h, user_id, "enviado", NOW, status=ReminderStatus.SENT)
    foreign = add(h, other, "ajeno", NOW + timedelta(hours=2))
    flying = add(h, user_id, "en vuelo", NOW + timedelta(hours=2), notify=NOW)
    claim(h, user_id, flying, NOW + timedelta(minutes=5))
    pending = add(h, user_id, "pendiente", NOW + timedelta(hours=2))
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        assert repo.cancel_reminder(sent, now=NOW) is CancelOutcome.GONE
        assert repo.cancel_reminder(foreign, now=NOW) is CancelOutcome.GONE
        assert repo.cancel_reminder(flying, now=NOW) is CancelOutcome.IN_FLIGHT
        assert repo.cancel_reminder(pending, now=NOW) is CancelOutcome.CANCELLED
    assert statuses(h, other) == {"ajeno": ReminderStatus.PENDING}


# ------------------------------------------------------------------- routing and help
def test_cancel_command_routes_deterministically():
    decision = route_turn(
        text="/cancelar a1b2c3",
        callback_data=None,
        state=ConversationState.ACTIVE,
        has_awaiting_time_reminder=True,
    )
    assert decision == RouteDecision(Target.REMINDER, Action.CANCEL_REMINDER)


def test_help_lists_the_cancel_command_with_a_code():
    assert "/cancelar <código>" in HELP_REPLY

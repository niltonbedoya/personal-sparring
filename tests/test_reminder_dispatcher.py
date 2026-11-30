"""S9 / D7: reminder dispatcher ("no deben fallar").

`dispatch_due(now, ...)` is driven directly with injected time and a RecordingNotifier.
Synthetic personas only.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import Session

from personal_sparring.domain.models import ReminderStatus
from personal_sparring.notifier import DeliveryError, RecordingNotifier
from personal_sparring.observability.logging import hash_user_id
from personal_sparring.persistence.repositories import (
    CancelOutcome,
    TenantRepository,
    UserDirectory,
)
from personal_sparring.scheduler.reminders import CLAIM_LEASE, MAX_ATTEMPTS, dispatch_due
from tests.graph_support import ListHandler

NOW = datetime(2026, 12, 6, 16, 0, tzinfo=UTC)  # Sunday 17:00 in Madrid
CHAT_A, CHAT_B = 1001, 1002


@pytest.fixture
def factory(engine):
    return lambda: Session(engine)


@pytest.fixture
def scheduler_logs():
    logger = logging.getLogger("personal_sparring.scheduler")
    handler = ListHandler()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler.records
    logger.removeHandler(handler)
    logger.setLevel(previous)


def user(engine, chat_id: int = CHAT_A) -> str:
    with Session(engine) as session:
        return UserDirectory(session).create_for_chat(chat_id, timezone="Europe/Madrid").id


def reminder(
    engine,
    user_id: str,
    task: str = "llamar a Ana",
    *,
    notify_at: datetime | None = NOW,
    due_at: datetime | None = None,
    status: ReminderStatus = ReminderStatus.PENDING,
) -> str:
    with Session(engine) as session:
        return (
            TenantRepository(session, user_id)
            .create_reminder(
                task=task,
                due_at=due_at or (notify_at + timedelta(hours=1) if notify_at else None),
                notify_at=notify_at,
                status=status,
            )
            .id
        )


def load(engine, user_id: str, reminder_id: str):
    with Session(engine) as session:
        return TenantRepository(session, user_id).get_reminder(reminder_id)


def run(now, factory, notifier, settings):
    return dispatch_due(now, session_factory=factory, notifier=notifier, settings=settings)


# ---------------------------------------------------------------------- delivery
def test_due_reminder_is_sent_once_and_marked_sent_after_delivery(engine, factory, settings):
    user_id = user(engine)
    reminder_id = reminder(engine, user_id)
    notifier = RecordingNotifier()
    report = run(NOW, factory, notifier, settings)
    [message] = notifier.sent
    assert message.chat_id == CHAT_A
    assert message.kind == "reminder"
    assert message.idempotency_key == f"reminder:{reminder_id}"
    assert message.text == "⏰ Recordatorio: llamar a Ana\n📅 domingo 6 de diciembre a las 18:00"
    stored = load(engine, user_id, reminder_id)
    assert stored.status == ReminderStatus.SENT
    assert stored.sent_at == NOW
    assert stored.attempts == 1
    assert stored.next_attempt_at is None
    assert stored.last_error is None
    assert (report.sent, report.retried, report.failed, report.errors) == (1, 0, 0, 0)
    # A later run never sends it again.
    run(NOW + timedelta(minutes=5), factory, notifier, settings)
    assert len(notifier.sent) == 1


def test_only_due_pending_reminders_are_sent(engine, factory, settings):
    user_id = user(engine)
    reminder(engine, user_id, "futuro", notify_at=NOW + timedelta(seconds=1))
    for status in (ReminderStatus.SENT, ReminderStatus.CANCELLED, ReminderStatus.FAILED):
        reminder(engine, user_id, status.value, status=status)
    reminder(engine, user_id, "sin hora", notify_at=None, status=ReminderStatus.AWAITING_TIME)
    due = reminder(engine, user_id, "ahora", notify_at=NOW)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    assert [m.idempotency_key for m in notifier.sent] == [f"reminder:{due}"]


def test_reminders_go_to_their_own_users_chat(engine, factory, settings):
    alice, bob = user(engine, CHAT_A), user(engine, CHAT_B)
    first = reminder(engine, alice, "tarea A", notify_at=NOW - timedelta(minutes=1))
    second = reminder(engine, bob, "tarea B", notify_at=NOW)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    sent = {m.idempotency_key: m.chat_id for m in notifier.sent}
    assert sent == {f"reminder:{first}": CHAT_A, f"reminder:{second}": CHAT_B}


# ------------------------------------------------------------- failures and backoff
def test_failed_delivery_is_retried_after_backoff(engine, factory, settings):
    user_id = user(engine)
    reminder_id = reminder(engine, user_id)
    notifier = RecordingNotifier(fail_times=1)
    report = run(NOW, factory, notifier, settings)
    assert notifier.sent == []
    stored = load(engine, user_id, reminder_id)
    assert stored.status == ReminderStatus.PENDING
    assert stored.attempts == 1
    assert stored.next_attempt_at == NOW + timedelta(minutes=1)
    assert stored.last_error == "DeliveryError"
    assert stored.sent_at is None
    assert (report.sent, report.retried) == (0, 1)

    run(NOW + timedelta(seconds=59), factory, notifier, settings)
    assert notifier.attempts == 1  # still inside the backoff window
    run(NOW + timedelta(minutes=1), factory, notifier, settings)
    assert len(notifier.sent) == 1
    stored = load(engine, user_id, reminder_id)
    assert stored.status == ReminderStatus.SENT
    assert stored.attempts == 2
    assert stored.last_error is None


def test_backoff_doubles_up_to_60_minutes_and_fails_after_20_attempts(
    engine, factory, settings, scheduler_logs
):
    user_id = user(engine)
    reminder_id = reminder(engine, user_id)
    notifier = RecordingNotifier(fail_times=1000)
    now, delays = NOW, []
    for _ in range(MAX_ATTEMPTS):
        run(now, factory, notifier, settings)
        stored = load(engine, user_id, reminder_id)
        if stored.next_attempt_at is None:
            break
        delays.append(int((stored.next_attempt_at - now).total_seconds() // 60))
        now = stored.next_attempt_at
    assert MAX_ATTEMPTS == 20
    assert delays == [1, 2, 4, 8, 16, 32] + [60] * 13
    assert stored.status == ReminderStatus.FAILED
    assert stored.attempts == 20
    assert notifier.attempts == 20
    run(now + timedelta(days=1), factory, notifier, settings)
    assert notifier.attempts == 20  # failed reminders are never retried
    [failed] = [r.fields for r in scheduler_logs if getattr(r, "event", "") == "reminder.failed"]
    assert failed["attempts"] == 20
    assert [r.levelno for r in scheduler_logs if r.event == "reminder.failed"] == [logging.ERROR]


class RaisingNotifier(RecordingNotifier):
    def __init__(self, exc: Exception) -> None:
        super().__init__()
        self.exc = exc

    def send(self, message) -> None:
        self.attempts += 1
        raise self.exc


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            DeliveryError("delivery failed after 3 attempts (ConnectError) Ana"),
            "DeliveryError:ConnectError",
        ),
        (DeliveryError("http_503 llamar a Ana"), "DeliveryError:http_503"),
        (DeliveryError("simulated failure for llamar a Ana"), "DeliveryError"),
        (RuntimeError("boom llamar a Ana"), "RuntimeError"),
    ],
)
def test_last_error_keeps_only_the_error_type_and_code(engine, factory, settings, exc, expected):
    user_id = user(engine)
    reminder_id = reminder(engine, user_id)
    report = run(NOW, factory, RaisingNotifier(exc), settings)
    stored = load(engine, user_id, reminder_id)
    assert stored.last_error == expected
    assert stored.status == ReminderStatus.PENDING
    assert stored.attempts == 1
    assert report.retried == 1


# ----------------------------------------------------------------------- catch-up
def test_reminder_more_than_5_minutes_late_is_labelled(engine, factory, settings):
    user_id = user(engine)
    late = reminder(engine, user_id, "tarde", notify_at=NOW - timedelta(minutes=5, seconds=1))
    on_time = reminder(engine, user_id, "a tiempo", notify_at=NOW - timedelta(minutes=5))
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)  # e.g. the first run after a restart
    texts = {m.idempotency_key: m.text for m in notifier.sent}
    assert texts[f"reminder:{late}"].startswith("⏰ Recordatorio (con retraso): tarde\n")
    assert texts[f"reminder:{on_time}"].startswith("⏰ Recordatorio: a tiempo\n")


def test_catch_up_sends_every_overdue_reminder_in_order(engine, factory, settings):
    user_id = user(engine)
    ids = [
        reminder(engine, user_id, f"t{index}", notify_at=NOW - timedelta(hours=index))
        for index in (3, 1, 2)
    ]
    notifier = RecordingNotifier()
    report = run(NOW, factory, notifier, settings)
    assert report.sent == 3
    assert [m.idempotency_key for m in notifier.sent] == [
        f"reminder:{ids[0]}",
        f"reminder:{ids[2]}",
        f"reminder:{ids[1]}",
    ]


# ------------------------------------------------------------------------ isolation
def test_one_failing_reminder_does_not_stop_the_others(engine, factory, settings):
    user_id = user(engine)
    first = reminder(engine, user_id, "primero", notify_at=NOW - timedelta(minutes=2))
    second = reminder(engine, user_id, "segundo", notify_at=NOW - timedelta(minutes=1))
    notifier = RecordingNotifier(fail_times=1)
    report = run(NOW, factory, notifier, settings)
    assert [m.idempotency_key for m in notifier.sent] == [f"reminder:{second}"]
    assert load(engine, user_id, first).status == ReminderStatus.PENDING
    assert load(engine, user_id, second).status == ReminderStatus.SENT
    assert (report.sent, report.retried) == (1, 1)


def test_an_exception_for_one_user_does_not_stop_the_others(
    engine, factory, settings, monkeypatch, scheduler_logs
):
    alice, bob = user(engine, CHAT_A), user(engine, CHAT_B)
    reminder(engine, alice, "tarea A")
    bob_reminder = reminder(engine, bob, "tarea B")
    original = TenantRepository.due_reminders

    def broken_for_alice(self, now):
        if self.user_id == alice:
            raise RuntimeError("storage exploded with tarea A")
        return original(self, now)

    monkeypatch.setattr(TenantRepository, "due_reminders", broken_for_alice)
    notifier = RecordingNotifier()
    report = run(NOW, factory, notifier, settings)
    assert [m.idempotency_key for m in notifier.sent] == [f"reminder:{bob_reminder}"]
    assert report.errors == 1
    [error] = [r.fields for r in scheduler_logs if r.event == "reminder.user_error"]
    assert error == {"user": hash_user_id(alice), "error_type": "RuntimeError"}


# ------------------------------------------------------------------- overlapping runs
class ReentrantNotifier(RecordingNotifier):
    """Starts a second, overlapping dispatch run while the first one is delivering."""

    def __init__(self, nested) -> None:
        super().__init__()
        self.nested = nested
        self.depth = 0

    def send(self, message) -> None:
        if self.depth == 0:
            self.depth += 1
            try:
                self.nested(self)
            finally:
                self.depth -= 1
        super().send(message)


def test_overlapping_runs_never_double_send(engine, factory, settings):
    user_id = user(engine)
    first = reminder(engine, user_id, "primero", notify_at=NOW - timedelta(minutes=2))
    second = reminder(engine, user_id, "segundo", notify_at=NOW - timedelta(minutes=1))
    # While the outer run delivers `first`, an overlapping run starts: it must skip the
    # in-flight `first` and deliver `second`; the outer run, which loaded `second`
    # before, must then lose the conditional claim instead of sending it again.
    notifier = ReentrantNotifier(lambda n: run(NOW, factory, n, settings))
    run(NOW, factory, notifier, settings)
    keys = [m.idempotency_key for m in notifier.sent]
    assert sorted(keys) == sorted([f"reminder:{first}", f"reminder:{second}"])
    assert len(keys) == 2
    for reminder_id in (first, second):
        stored = load(engine, user_id, reminder_id)
        assert stored.status == ReminderStatus.SENT
        assert stored.attempts == 1


def test_a_cancelled_reminder_is_not_sent(engine, factory, settings):
    user_id = user(engine)
    reminder_id = reminder(engine, user_id)
    with Session(engine) as session:
        outcome = TenantRepository(session, user_id).cancel_reminder(reminder_id, now=NOW)
        assert outcome is CancelOutcome.CANCELLED
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    assert notifier.sent == []


# ---------------------------------------------------------------------------- logs
def test_logs_never_carry_task_text_or_raw_ids(engine, factory, settings, scheduler_logs):
    user_id = user(engine)
    sent_id = reminder(engine, user_id, "PRIVATE-TASK uno")
    retry_id = reminder(engine, user_id, "PRIVATE-TASK dos", notify_at=NOW + timedelta(seconds=1))
    run(NOW, factory, RecordingNotifier(), settings)
    run(NOW + timedelta(seconds=1), factory, RecordingNotifier(fail_times=1), settings)
    events = {r.event for r in scheduler_logs}
    assert {"reminder.sent", "reminder.retry", "reminder.dispatch"} <= events
    dumped = repr([(r.getMessage(), getattr(r, "fields", {})) for r in scheduler_logs])
    for forbidden in ("PRIVATE-TASK", user_id, sent_id, retry_id):
        assert forbidden not in dumped
    [sent] = [r.fields for r in scheduler_logs if r.event == "reminder.sent"]
    assert sent["user"] == hash_user_id(user_id)
    assert sent["reminder"] == hash_user_id(sent_id)
    assert sent["late"] is False


def test_a_claim_needs_the_attempt_count_the_run_saw(engine):
    """Two runs that read the same reminder: only the first claim wins, even while the
    reminder is still pending (the winner is delivering it)."""
    user_id = user(engine)
    reminder_id = reminder(engine, user_id)
    lease = NOW + timedelta(minutes=5)
    with Session(engine) as first, Session(engine) as second:
        run_a, run_b = TenantRepository(first, user_id), TenantRepository(second, user_id)
        assert [r.attempts for r in run_b.due_reminders(NOW)] == [0]
        assert run_a.claim_reminder(reminder_id, attempts=0, lease_until=lease) is True
        assert run_b.claim_reminder(reminder_id, attempts=0, lease_until=lease) is False
        assert run_b.mark_reminder_sent(reminder_id, attempts=0, sent_at=NOW) is False
    stored = load(engine, user_id, reminder_id)
    assert stored.status == ReminderStatus.PENDING
    assert stored.attempts == 1
    assert stored.next_attempt_at == lease


# ------------------------------------------------- fresh clock after a slow send (L16)
def test_backoff_and_sent_time_use_a_clock_reading_taken_after_the_send(engine, factory, settings):
    user_id = user(engine)
    failing = reminder(engine, user_id, "falla", notify_at=NOW - timedelta(minutes=1))
    after_send = NOW + timedelta(minutes=10)  # the notifier was slow (retries, timeouts)
    dispatch_due(
        NOW,
        session_factory=factory,
        notifier=RecordingNotifier(fail_times=1),
        settings=settings,
        clock=lambda: after_send,
    )
    stored = load(engine, user_id, failing)
    assert stored.next_attempt_at == after_send + timedelta(minutes=1)

    later = NOW + timedelta(minutes=12)
    dispatch_due(
        later,
        session_factory=factory,
        notifier=RecordingNotifier(),
        settings=settings,
        clock=lambda: later + timedelta(seconds=30),
    )
    stored = load(engine, user_id, failing)
    assert stored.status == ReminderStatus.SENT
    assert stored.sent_at == later + timedelta(seconds=30)


# ------------------------------------------------ crash while delivering (L16, item 8)
def test_a_claim_left_by_a_dead_process_is_redelivered_once_after_the_lease(
    engine, factory, settings
):
    user_id = user(engine)
    reminder_id = reminder(engine, user_id)
    with Session(engine) as session:  # a run claimed it and the process died mid-send
        assert TenantRepository(session, user_id).claim_reminder(
            reminder_id, attempts=0, lease_until=NOW + CLAIM_LEASE
        )
    notifier = RecordingNotifier()
    run(NOW + CLAIM_LEASE - timedelta(seconds=1), factory, notifier, settings)
    assert notifier.sent == []  # the lease still protects the (dead) delivery
    run(NOW + CLAIM_LEASE, factory, notifier, settings)
    run(NOW + CLAIM_LEASE + timedelta(minutes=1), factory, notifier, settings)
    assert [m.idempotency_key for m in notifier.sent] == [f"reminder:{reminder_id}"]
    stored = load(engine, user_id, reminder_id)
    assert stored.status == ReminderStatus.SENT
    assert stored.attempts == 2
    assert stored.last_error is None
    assert stored.next_attempt_at is None


def test_reminders_of_chats_removed_from_the_whitelist_are_not_sent(engine, factory, settings):
    """CLAUDE.md §7: only ALLOWED_CHAT_IDS are served, also by background jobs."""
    revoked = user(engine, chat_id=3003)  # not in settings.allowed_chat_ids
    revoked_id = reminder(engine, revoked)
    allowed = user(engine)
    reminder(engine, allowed, "regar plantas")
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    assert [m.chat_id for m in notifier.sent] == [CHAT_A]
    stored = load(engine, revoked, revoked_id)
    assert stored.status == ReminderStatus.PENDING  # kept, delivered if the chat is re-allowed
    assert stored.attempts == 0

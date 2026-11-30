"""S10 / D8: weekly digest (deterministic template, no LLM, once per user and ISO week).

Synthetic personas only.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from sqlmodel import Session, select

from personal_sparring.domain.models import (
    ChronicleCategory,
    ConversationState,
    DigestRun,
    FrontWeight,
    ReminderStatus,
)
from personal_sparring.notifier import RecordingNotifier
from personal_sparring.observability.logging import hash_user_id
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from personal_sparring.scheduler.dates import iso_week_key
from personal_sparring.scheduler.digest import EMPTY_DIGEST_TEXT, send_weekly_digests
from tests.graph_support import ListHandler

MADRID = ZoneInfo("Europe/Madrid")
NOW = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)  # Sunday 29 Nov 2026, 19:00 Madrid (W48)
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


def user(engine, chat_id: int = CHAT_A, *, active: bool = True) -> str:
    with Session(engine) as session:
        user_id = UserDirectory(session).create_for_chat(chat_id, timezone="Europe/Madrid").id
        if active:
            TenantRepository(session, user_id).set_state(ConversationState.ACTIVE)
        return user_id


def run(now, factory, notifier, settings, **kwargs):
    return send_weekly_digests(
        now, session_factory=factory, notifier=notifier, settings=settings, **kwargs
    )


def runs(engine) -> list[tuple[str, str]]:
    with Session(engine) as session:
        return [(r.user_id, r.period_key) for r in session.exec(select(DigestRun)).all()]


# ------------------------------------------------------------------ ISO week keys
@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (datetime(2026, 11, 29, 18, 0, tzinfo=UTC), "2026-W48"),
        (datetime(2026, 12, 31, 12, 0, tzinfo=UTC), "2026-W53"),
        (datetime(2027, 1, 3, 18, 0, tzinfo=UTC), "2026-W53"),  # Sunday, still ISO 2026
        (datetime(2027, 1, 3, 23, 30, tzinfo=UTC), "2027-W01"),  # already Monday in Madrid
        (datetime(2027, 1, 4, 8, 0, tzinfo=UTC), "2027-W01"),
        (datetime(2025, 12, 28, 18, 0, tzinfo=UTC), "2025-W52"),
        (datetime(2025, 12, 29, 8, 0, tzinfo=UTC), "2026-W01"),  # Monday, already ISO 2026
    ],
)
def test_period_key_is_the_iso_week_in_the_users_timezone(now, expected):
    assert iso_week_key(now, MADRID) == expected


# ------------------------------------------------------------------------- content
def seed(engine, user_id: str) -> None:
    with Session(engine) as session:
        repo = TenantRepository(session, user_id)
        repo.upsert_front("Zeta", weight=FrontWeight.LOW)
        repo.upsert_front("Beta", weight=FrontWeight.HIGH, status="en curso")
        repo.upsert_front("Alfa", weight=FrontWeight.HIGH)
        repo.upsert_front("Medio", weight=FrontWeight.MEDIUM, status="pausado")
        repo.upsert_front("Cerrado", weight=FrontWeight.RELEASED)
        repo.upsert_front("Sin peso")
        repo.create_proposal(
            category=ChronicleCategory.KEY_DECISIONS, title="No aceptar el cliente", summary="s"
        )
        for task, due, status in [
            ("llamar a Ana", NOW + timedelta(days=1), ReminderStatus.PENDING),
            ("pagar", NOW + timedelta(hours=2), ReminderStatus.PENDING),
            ("lejano", NOW + timedelta(days=8), ReminderStatus.PENDING),
            ("cancelado", NOW + timedelta(days=1), ReminderStatus.CANCELLED),
            ("enviado", NOW - timedelta(days=1), ReminderStatus.SENT),
            ("no entregado", NOW - timedelta(days=2), ReminderStatus.FAILED),
            ("fallo antiguo", NOW - timedelta(days=20), ReminderStatus.FAILED),
        ]:
            repo.create_reminder(task=task, due_at=due, notify_at=due, status=status)


def test_digest_lists_fronts_proposals_upcoming_and_failed_reminders(engine, factory, settings):
    user_id = user(engine)
    seed(engine, user_id)
    notifier = RecordingNotifier()
    report = run(NOW, factory, notifier, settings)
    [message] = notifier.sent
    assert message.chat_id == CHAT_A
    assert message.kind == "digest"
    assert message.idempotency_key == f"digest:{user_id}:2026-W48"
    assert message.text == "\n".join(
        [
            "📊 Tu resumen semanal (2026-W48)",
            "",
            "⚖️ Frentes activos por peso:",
            "• Alfa — peso alto",
            "• Beta — peso alto · en curso",
            "• Medio — peso medio · pausado",
            "• Zeta — peso bajo",
            "• Sin peso — peso sin definir",
            "",
            "📓 Propuestas de bitácora pendientes:",
            "• No aceptar el cliente",
            "",
            "⏰ Próximos 7 días:",
            "• domingo 29 de noviembre a las 21:00 — pagar",
            "• lunes 30 de noviembre a las 19:00 — llamar a Ana",
            "",
            "⚠️ Recordatorios que no pude entregar:",
            "• viernes 27 de noviembre a las 19:00 — no entregado",
        ]
    )
    assert (report.sent, report.skipped, report.failed, report.errors) == (1, 0, 0, 0)
    assert runs(engine) == [(user_id, "2026-W48")]


def test_user_with_nothing_to_report_gets_a_short_digest(engine, factory, settings):
    user_id = user(engine)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    [message] = notifier.sent
    assert message.text == EMPTY_DIGEST_TEXT.format(period="2026-W48")
    assert runs(engine) == [(user_id, "2026-W48")]


def test_sections_without_items_say_so(engine, factory, settings):
    user_id = user(engine)
    with Session(engine) as session:
        TenantRepository(session, user_id).upsert_front("Alfa", weight=FrontWeight.HIGH)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    text = notifier.sent[0].text
    assert "📓 Propuestas de bitácora pendientes:\n• Ninguna." in text
    assert "⏰ Próximos 7 días:\n• Nada programado." in text
    assert "⚠️" not in text  # the failed section only appears when there is something


def test_long_sections_are_capped(engine, factory, settings):
    user_id = user(engine)
    with Session(engine) as session:
        repo = TenantRepository(session, user_id)
        for index in range(13):
            repo.upsert_front(f"Frente {index:02d}", weight=FrontWeight.MEDIUM)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    text = notifier.sent[0].text
    assert "• Frente 09 — peso medio" in text
    assert "Frente 10" not in text
    assert "… y 3 más" in text


# ----------------------------------------------------------------- once per week
def test_a_week_is_sent_once_per_user(engine, factory, settings):
    user_id = user(engine)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    report = run(NOW + timedelta(hours=3), factory, notifier, settings)  # same ISO week
    assert len(notifier.sent) == 1
    assert report.skipped == 1
    run(NOW + timedelta(days=7), factory, notifier, settings)
    assert [m.idempotency_key for m in notifier.sent] == [
        f"digest:{user_id}:2026-W48",
        f"digest:{user_id}:2026-W49",
    ]
    assert sorted(runs(engine)) == [(user_id, "2026-W48"), (user_id, "2026-W49")]


def test_failed_delivery_is_not_marked_and_is_sent_on_the_next_run(engine, factory, settings):
    user_id = user(engine)
    notifier = RecordingNotifier(fail_times=1)
    report = run(NOW, factory, notifier, settings)
    assert notifier.sent == []
    assert report.failed == 1
    assert runs(engine) == []
    run(NOW + timedelta(minutes=15), factory, notifier, settings)
    assert [m.idempotency_key for m in notifier.sent] == [f"digest:{user_id}:2026-W48"]
    assert runs(engine) == [(user_id, "2026-W48")]


def test_a_retry_keeps_the_period_of_the_original_run(engine, factory, settings):
    user_id = user(engine)
    late_sunday = datetime(2026, 11, 29, 22, 50, tzinfo=UTC)  # 23:50 Madrid, W48
    notifier = RecordingNotifier(fail_times=1)
    run(late_sunday, factory, notifier, settings)
    run(late_sunday + timedelta(minutes=15), factory, notifier, settings, period_of=late_sunday)
    assert [m.idempotency_key for m in notifier.sent] == [f"digest:{user_id}:2026-W48"]


def test_record_digest_is_unique_per_user_and_period(engine):
    user_id = user(engine)
    with Session(engine) as session:
        repo = TenantRepository(session, user_id)
        assert repo.record_digest("2026-W48", sent_at=NOW) is True
        assert repo.record_digest("2026-W48", sent_at=NOW) is False
        assert repo.has_digest("2026-W48") is True
        assert repo.has_digest("2026-W49") is False


# ------------------------------------------------------------------------ isolation
def test_each_user_gets_only_their_own_data(engine, factory, settings):
    alice, bob = user(engine, CHAT_A), user(engine, CHAT_B)
    with Session(engine) as session:
        TenantRepository(session, alice).upsert_front("ALICE-FRONT", weight=FrontWeight.HIGH)
        TenantRepository(session, bob).upsert_front("BOB-FRONT", weight=FrontWeight.HIGH)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    texts = {m.chat_id: m.text for m in notifier.sent}
    assert "ALICE-FRONT" in texts[CHAT_A] and "BOB-FRONT" not in texts[CHAT_A]
    assert "BOB-FRONT" in texts[CHAT_B] and "ALICE-FRONT" not in texts[CHAT_B]
    assert {m.idempotency_key for m in notifier.sent} == {
        f"digest:{alice}:2026-W48",
        f"digest:{bob}:2026-W48",
    }


def test_one_failing_user_does_not_stop_the_others(
    engine, factory, settings, monkeypatch, scheduler_logs
):
    alice, bob = user(engine, CHAT_A), user(engine, CHAT_B)
    original = TenantRepository.list_fronts

    def broken_for_alice(self):
        if self.user_id == alice:
            raise RuntimeError("storage exploded")
        return original(self)

    monkeypatch.setattr(TenantRepository, "list_fronts", broken_for_alice)
    notifier = RecordingNotifier()
    report = run(NOW, factory, notifier, settings)
    assert [m.chat_id for m in notifier.sent] == [CHAT_B]
    assert report.errors == 1
    assert runs(engine) == [(bob, "2026-W48")]
    [error] = [r.fields for r in scheduler_logs if r.event == "digest.user_error"]
    assert error == {"user": hash_user_id(alice), "error_type": "RuntimeError"}


def test_logs_carry_no_private_data(engine, factory, settings, scheduler_logs):
    user_id = user(engine)
    with Session(engine) as session:
        TenantRepository(session, user_id).upsert_front("PRIVATE-FRONT", weight=FrontWeight.HIGH)
    run(NOW, factory, RecordingNotifier(), settings)
    run(NOW + timedelta(days=7), factory, RecordingNotifier(fail_times=1), settings)
    events = {r.event for r in scheduler_logs}
    assert {"digest.sent", "digest.failed", "digest.run"} <= events
    dumped = repr([(r.getMessage(), getattr(r, "fields", {})) for r in scheduler_logs])
    assert "PRIVATE-FRONT" not in dumped
    assert user_id not in dumped


def test_digest_is_not_sent_to_chats_removed_from_the_whitelist(engine, factory, settings):
    """CLAUDE.md §7: only ALLOWED_CHAT_IDS are served, also by background jobs."""
    user(engine, chat_id=3003)  # not in settings.allowed_chat_ids
    user(engine)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    assert [m.chat_id for m in notifier.sent] == [CHAT_A]
    assert len(runs(engine)) == 1


def test_digest_is_not_sent_to_users_still_in_onboarding(engine, factory, settings):
    user(engine, active=False)
    user(engine, chat_id=CHAT_B)
    notifier = RecordingNotifier()
    run(NOW, factory, notifier, settings)
    assert [m.chat_id for m in notifier.sent] == [CHAT_B]

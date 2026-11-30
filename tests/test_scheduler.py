"""D7/D8 wiring: APScheduler jobs and the FastAPI lifespan.

Job functions are called directly with an injected clock; the scheduler is only started
in the lifespan test. Synthetic personas only.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta

import pytest
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlmodel import Session, select

from personal_sparring.api.app import create_app
from personal_sparring.config import Settings
from personal_sparring.domain.models import ConversationState, Reminder
from personal_sparring.llm.base import FakeLLM
from personal_sparring.notifier import RecordingNotifier
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from personal_sparring.scheduler.jobs import (
    DIGEST_CATCH_UP_JOB_ID,
    DIGEST_JOB_ID,
    DIGEST_MAX_RETRIES,
    DIGEST_MISFIRE_GRACE_SECONDS,
    DIGEST_RETRY_DELAY,
    DIGEST_RETRY_JOB_ID,
    REMINDER_JOB_ID,
    build_scheduler,
)
from tests.conftest import ALLOWED_CHAT, TEST_SECRET
from tests.graph_support import ListHandler

NOW = datetime(2026, 11, 29, 18, 0, tzinfo=UTC)  # Sunday 19:00 in Madrid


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


def scheduler_for(factory, notifier, settings, now=NOW):
    return build_scheduler(
        session_factory=factory, notifier=notifier, settings=settings, clock=lambda: now
    )


def due_reminder(engine) -> str:
    with Session(engine) as session:
        user = UserDirectory(session).create_for_chat(ALLOWED_CHAT, timezone="Europe/Madrid")
        TenantRepository(session, user.id).set_state(ConversationState.ACTIVE)
        return (
            TenantRepository(session, user.id)
            .create_reminder(task="llamar", due_at=NOW, notify_at=NOW - timedelta(minutes=1))
            .id
        )


# ---------------------------------------------------------------------------- jobs
def test_scheduler_has_the_reminder_poll_and_the_digest_cron(factory, settings):
    scheduler = scheduler_for(factory, RecordingNotifier(), settings)
    jobs = {job.id: job for job in scheduler.get_jobs()}
    assert set(jobs) == {REMINDER_JOB_ID, DIGEST_JOB_ID, DIGEST_CATCH_UP_JOB_ID}
    assert jobs[DIGEST_CATCH_UP_JOB_ID].trigger.run_date == NOW  # once, right at startup

    poll = jobs[REMINDER_JOB_ID]
    assert isinstance(poll.trigger, IntervalTrigger)
    assert poll.trigger.interval == timedelta(seconds=settings.reminder_poll_seconds)
    assert poll.max_instances == 1
    assert poll.coalesce is True
    assert poll.next_run_time == NOW  # catch-up run right at startup

    digest = jobs[DIGEST_JOB_ID]
    assert isinstance(digest.trigger, CronTrigger)
    assert str(digest.trigger.timezone) == "Europe/Madrid"
    assert digest.max_instances == 1
    assert digest.coalesce is True
    # "0 19 * * sun" in Europe/Madrid: next Sunday 19:00 local (CET, UTC+1).
    after = datetime(2026, 11, 30, 10, 0, tzinfo=UTC)
    assert digest.trigger.get_next_fire_time(None, after) == datetime(
        2026, 12, 6, 18, 0, tzinfo=UTC
    )


def test_reminder_job_dispatches_with_the_injected_clock(engine, factory, settings):
    reminder_id = due_reminder(engine)
    notifier = RecordingNotifier()
    scheduler_for(factory, notifier, settings).get_job(REMINDER_JOB_ID).func()
    assert [m.idempotency_key for m in notifier.sent] == [f"reminder:{reminder_id}"]


def test_digest_job_sends_the_digest(engine, factory, settings):
    due_reminder(engine)
    notifier = RecordingNotifier()
    scheduler_for(factory, notifier, settings).get_job(DIGEST_JOB_ID).func()
    assert [m.kind for m in notifier.sent] == ["digest"]


def test_failed_digest_is_retried_with_the_same_period_then_gives_up(engine, factory, settings):
    due_reminder(engine)
    notifier = RecordingNotifier(fail_times=100)
    scheduler = scheduler_for(factory, notifier, settings)
    scheduler.get_job(DIGEST_JOB_ID).func()
    for retry in range(1, DIGEST_MAX_RETRIES + 1):
        job = scheduler.get_job(DIGEST_RETRY_JOB_ID)
        assert isinstance(job.trigger, DateTrigger)
        assert job.trigger.run_date == NOW + DIGEST_RETRY_DELAY
        assert job.kwargs == {"retry": retry, "period_of": NOW}
        scheduler.remove_job(DIGEST_RETRY_JOB_ID)
        job.func(**job.kwargs)
    assert scheduler.get_job(DIGEST_RETRY_JOB_ID) is None
    assert notifier.attempts == 1 + DIGEST_MAX_RETRIES


def test_job_errors_are_contained_and_logged(settings, scheduler_logs):
    def broken_factory():
        raise RuntimeError("database unavailable")

    scheduler = scheduler_for(broken_factory, RecordingNotifier(), settings)
    scheduler.get_job(REMINDER_JOB_ID).func()
    scheduler.get_job(DIGEST_JOB_ID).func()
    errors = [r.fields for r in scheduler_logs if r.event == "scheduler.job_error"]
    assert errors == [
        {"job": REMINDER_JOB_ID, "error_type": "RuntimeError"},
        {"job": DIGEST_JOB_ID, "error_type": "RuntimeError"},
    ]


# ------------------------------------------------------------------------ lifespan
def test_lifespan_starts_and_stops_the_scheduler_when_enabled(settings):
    enabled = settings.model_copy(update={"enable_scheduler": True})
    app = create_app(enabled, llm=FakeLLM(), notifier=RecordingNotifier(), checkpointer="memory")
    with TestClient(app) as client:
        scheduler = app.state.scheduler
        assert scheduler.running
        ids = {job.id for job in scheduler.get_jobs()}
        # The one-shot startup catch-up may already have run and left the job store.
        assert {REMINDER_JOB_ID, DIGEST_JOB_ID} <= ids
        assert ids <= {REMINDER_JOB_ID, DIGEST_JOB_ID, DIGEST_CATCH_UP_JOB_ID}
        assert client.get("/health").json() == {"status": "ok"}
    assert not scheduler.running


def test_no_scheduler_when_disabled(settings):
    app = create_app(settings, llm=FakeLLM(), notifier=RecordingNotifier(), checkpointer="memory")
    with TestClient(app):
        assert app.state.scheduler is None


# -------------------------------------------------------------------------- config
@pytest.mark.parametrize("cron", ["not a cron", "0 25 * * sun", "0 19 * *"])
def test_invalid_digest_cron_is_rejected_at_startup(cron):
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            webhook_secret=TEST_SECRET,
            allowed_chat_ids=str(ALLOWED_CHAT),
            weekly_digest_cron=cron,
        )


@pytest.mark.parametrize("cron", ["0 19 * * 0", "0 19 * * 1-5", "0 19 * * sun,6"])
def test_numeric_weekdays_are_rejected_because_apscheduler_counts_from_monday(cron):
    """Standard crontab reads 0 as Sunday, APScheduler as Monday: names avoid the trap."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            webhook_secret=TEST_SECRET,
            allowed_chat_ids=str(ALLOWED_CHAT),
            weekly_digest_cron=cron,
        )


@pytest.mark.parametrize("cron", ["0 19 * * sun", "30 8 * * mon-fri", "0 9 1 * *"])
def test_named_or_wildcard_weekdays_are_accepted(cron):
    settings = Settings(
        _env_file=None,
        webhook_secret=TEST_SECRET,
        allowed_chat_ids=str(ALLOWED_CHAT),
        weekly_digest_cron=cron,
    )
    assert settings.weekly_digest_cron == cron


# ------------------------------------------- digest after downtime and slow runs (L16)
def digest_keys(notifier) -> list[str]:
    return [m.idempotency_key for m in notifier.sent if m.kind == "digest"]


@pytest.mark.parametrize(
    ("startup", "expected_runs"),
    [
        (NOW + timedelta(hours=1), 1),  # restarted one hour after Sunday 19:00
        (NOW + timedelta(hours=6), 1),  # at the edge of the 6 h grace window
        (NOW + timedelta(hours=6, minutes=1), 0),  # too late: next week's digest instead
        (NOW - timedelta(minutes=1), 0),  # before this week's fire time
        (NOW + timedelta(days=3), 0),
    ],
)
def test_startup_catch_up_sends_a_digest_missed_while_down(
    engine, factory, settings, startup, expected_runs
):
    user_id = due_user(engine)
    notifier = RecordingNotifier()
    scheduler_for(factory, notifier, settings, now=startup).get_job(DIGEST_CATCH_UP_JOB_ID).func()
    assert digest_keys(notifier) == [f"digest:{user_id}:2026-W48"] * expected_runs


def test_startup_catch_up_does_not_resend_a_delivered_digest(engine, factory, settings):
    due_user(engine)
    notifier = RecordingNotifier()
    scheduler_for(factory, notifier, settings).get_job(DIGEST_JOB_ID).func()  # sent at 19:00
    restarted = scheduler_for(factory, notifier, settings, now=NOW + timedelta(hours=2))
    restarted.get_job(DIGEST_CATCH_UP_JOB_ID).func()
    assert len(digest_keys(notifier)) == 1


def test_startup_catch_up_after_midnight_keeps_the_missed_week(engine, factory, settings):
    user_id = due_user(engine)
    notifier = RecordingNotifier()
    monday = NOW + timedelta(hours=5, minutes=30)  # Monday 00:30 in Madrid: ISO week 49
    scheduler_for(factory, notifier, settings, now=monday).get_job(DIGEST_CATCH_UP_JOB_ID).func()
    assert digest_keys(notifier) == [f"digest:{user_id}:2026-W48"]


class SlowFailingNotifier(RecordingNotifier):
    """Every send fails after advancing the shared clock (a slow run)."""

    def __init__(self, times: dict, step: timedelta) -> None:
        super().__init__(fail_times=10**6)
        self.times = times
        self.step = step

    def send(self, message) -> None:
        self.times["now"] += self.step
        super().send(message)


def test_digest_retry_is_scheduled_from_the_end_of_a_slow_run(engine, factory, settings):
    due_user(engine)
    times = {"now": NOW}
    notifier = SlowFailingNotifier(times, timedelta(minutes=20))
    scheduler = build_scheduler(
        session_factory=factory, notifier=notifier, settings=settings, clock=lambda: times["now"]
    )
    scheduler.get_job(DIGEST_JOB_ID).func()
    job = scheduler.get_job(DIGEST_RETRY_JOB_ID)
    assert job.trigger.run_date == NOW + timedelta(minutes=20) + DIGEST_RETRY_DELAY
    assert job.misfire_grace_time == DIGEST_MISFIRE_GRACE_SECONDS
    assert job.kwargs == {"retry": 1, "period_of": NOW}


def test_reminder_job_passes_its_clock_to_the_dispatcher(engine, factory, settings):
    due_reminder(engine)
    times = {"now": NOW}
    notifier = SlowFailingNotifier(times, timedelta(minutes=10))
    scheduler = build_scheduler(
        session_factory=factory, notifier=notifier, settings=settings, clock=lambda: times["now"]
    )
    scheduler.get_job(REMINDER_JOB_ID).func()
    with Session(engine) as session:
        [stored] = session.exec(select(Reminder)).all()
    assert stored.next_attempt_at == NOW + timedelta(minutes=11)


def due_user(engine) -> str:
    """An active user: users still in onboarding get no digest."""
    with Session(engine) as session:
        user_id = UserDirectory(session).create_for_chat(ALLOWED_CHAT, timezone="Europe/Madrid").id
        TenantRepository(session, user_id).set_state(ConversationState.ACTIVE)
        return user_id

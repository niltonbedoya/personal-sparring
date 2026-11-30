"""APScheduler wiring (D7, D8): the reminder poll and the weekly digest cron.

The FastAPI lifespan starts the scheduler only when `ENABLE_SCHEDULER` is true; the app
runs a single uvicorn worker, so each job runs in exactly one process. Job bodies never
raise: unexpected errors are logged by type and the next run tries again.

The job store lives in memory, so a cron fire time missed while the process was down is
not remembered across a restart: a one-shot startup job sends the digest when the last
fire time is less than `DIGEST_MISFIRE_GRACE_SECONDS` old (`DigestRun` keeps it
idempotent if it had already been delivered).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timedelta

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger
from sqlmodel import Session

from personal_sparring.config import Settings
from personal_sparring.domain.clock import utcnow
from personal_sparring.notifier import Notifier
from personal_sparring.observability.logging import log_event
from personal_sparring.scheduler.digest import send_weekly_digests
from personal_sparring.scheduler.reminders import dispatch_due

logger = logging.getLogger("personal_sparring.scheduler")

REMINDER_JOB_ID = "reminder-poll"
DIGEST_JOB_ID = "weekly-digest"
DIGEST_RETRY_JOB_ID = "weekly-digest-retry"
DIGEST_CATCH_UP_JOB_ID = "weekly-digest-catch-up"
DIGEST_RETRY_DELAY = timedelta(minutes=15)
DIGEST_MAX_RETRIES = 3
# How late a digest may still run. APScheduler applies it only while the process is up
# (a busy or suspended scheduler); after a restart the startup catch-up applies it.
DIGEST_MISFIRE_GRACE_SECONDS = 6 * 3600
DIGEST_MISFIRE_GRACE = timedelta(seconds=DIGEST_MISFIRE_GRACE_SECONDS)


def digest_trigger(settings: Settings) -> CronTrigger:
    """`WEEKLY_DIGEST_CRON` (crontab syntax) in `TIMEZONE`."""
    return CronTrigger.from_crontab(settings.weekly_digest_cron, timezone=settings.tz)


def build_scheduler(
    *,
    session_factory: Callable[[], Session],
    notifier: Notifier,
    settings: Settings,
    clock: Callable[[], datetime] = utcnow,
) -> BackgroundScheduler:
    scheduler = BackgroundScheduler(timezone=settings.tz)
    cron = digest_trigger(settings)

    def poll_reminders() -> None:
        try:
            dispatch_due(
                clock(),
                session_factory=session_factory,
                notifier=notifier,
                settings=settings,
                clock=clock,
            )
        except Exception as exc:  # noqa: BLE001 - the next poll tries again
            _job_error(REMINDER_JOB_ID, exc)

    def weekly_digest(retry: int = 0, period_of: datetime | None = None) -> None:
        job_id = DIGEST_RETRY_JOB_ID if retry else DIGEST_JOB_ID
        try:
            now = clock()
            period = period_of or now
            report = send_weekly_digests(
                now,
                session_factory=session_factory,
                notifier=notifier,
                settings=settings,
                period_of=period,
            )
        except Exception as exc:  # noqa: BLE001 - logged; the next week runs again
            _job_error(job_id, exc)
            return
        if report.failed and retry < DIGEST_MAX_RETRIES:
            # Users already served are skipped (DigestRun), so only failures are retried.
            # The delay counts from the end of this run, which may have been slow.
            scheduler.add_job(
                weekly_digest,
                "date",
                run_date=clock() + DIGEST_RETRY_DELAY,
                kwargs={"retry": retry + 1, "period_of": period},
                id=DIGEST_RETRY_JOB_ID,
                replace_existing=True,
                misfire_grace_time=DIGEST_MISFIRE_GRACE_SECONDS,
            )

    def digest_catch_up() -> None:
        try:
            now = clock()
            # The first fire time inside the grace window, if it has already passed.
            missed = cron.get_next_fire_time(None, now - DIGEST_MISFIRE_GRACE)
        except Exception as exc:  # noqa: BLE001 - logged; the cron still runs
            _job_error(DIGEST_CATCH_UP_JOB_ID, exc)
            return
        if missed is not None and missed <= now:
            log_event(logger, "digest.catch_up")
            weekly_digest(period_of=missed)

    scheduler.add_job(
        poll_reminders,
        IntervalTrigger(seconds=settings.reminder_poll_seconds, timezone=settings.tz),
        id=REMINDER_JOB_ID,
        max_instances=1,
        coalesce=True,
        next_run_time=clock(),  # catch-up right after startup
    )
    scheduler.add_job(
        digest_catch_up,
        "date",
        run_date=clock(),
        id=DIGEST_CATCH_UP_JOB_ID,
        misfire_grace_time=DIGEST_MISFIRE_GRACE_SECONDS,
    )
    scheduler.add_job(
        weekly_digest,
        cron,
        id=DIGEST_JOB_ID,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=DIGEST_MISFIRE_GRACE_SECONDS,
    )
    return scheduler


def _job_error(job_id: str, exc: Exception) -> None:
    log_event(
        logger,
        "scheduler.job_error",
        level=logging.ERROR,
        job=job_id,
        error_type=type(exc).__name__,
    )

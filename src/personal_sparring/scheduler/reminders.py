"""Reminder dispatcher (D7, S9: "no deben fallar").

`dispatch_due(now, ...)` is a pure function of the injected time, the database and the
notifier, so the scheduler job and the tests drive it the same way:

- users are iterated through `UserDirectory` and every read or write goes through their
  `TenantRepository` (always `user_id`-scoped);
- `now` selects the due reminders; leases, sent times and backoffs use a fresh `clock()`
  reading, so a slow delivery never schedules a retry (or a lease) in the past;
- a due reminder is claimed with a conditional UPDATE before it is sent, and marked
  `sent` only after the notifier accepted it, so overlapping runs never double-send and
  a crash mid-delivery is retried after the claim lease (n8n dedupes on the
  `reminder:<id>` idempotency key);
- a failed attempt backs off exponentially (1, 2, 4 ... capped at 60 minutes) and the
  reminder becomes `failed` after 20 attempts (logged as an error, listed in the digest);
- a reminder delivered more than 5 minutes after its notice time (downtime catch-up or
  retries) says "(con retraso)";
- one failing reminder or user never stops the others. Logs carry hashed ids only.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlmodel import Session

from personal_sparring.config import Settings
from personal_sparring.domain.models import Reminder
from personal_sparring.notifier import DeliveryError, Notifier, OutboundMessage
from personal_sparring.observability.logging import hash_user_id, log_event
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from personal_sparring.scheduler.dates import format_local, zone_or

logger = logging.getLogger("personal_sparring.scheduler")

MAX_ATTEMPTS = 20
BACKOFF_CAP = timedelta(minutes=60)
# Longer than the notifier's worst case (3 tries x outbound timeout + pauses), so a run
# that is still delivering is never overtaken; a crashed run is retried after it.
CLAIM_LEASE = timedelta(minutes=5)
LATE_AFTER = timedelta(minutes=5)

REMINDER_TEXT = "⏰ Recordatorio: {task}\n📅 {due}"
LATE_REMINDER_TEXT = "⏰ Recordatorio (con retraso): {task}\n📅 {due}"

# Only error codes are kept from exception messages (they may embed private text).
_ERROR_CODE = re.compile(r"\b(?:http_\d{3}|[A-Z][A-Za-z]*(?:Error|Timeout))\b")


def backoff(attempts: int) -> timedelta:
    """Delay after the `attempts`-th failed attempt: 1, 2, 4 ... minutes, capped at 60."""
    return min(timedelta(minutes=2 ** max(attempts - 1, 0)), BACKOFF_CAP)


def error_code(exc: BaseException) -> str:
    name = type(exc).__name__
    if isinstance(exc, DeliveryError):
        match = _ERROR_CODE.search(str(exc))
        if match and match.group(0) != name:
            return f"{name}:{match.group(0)}"
    return name


@dataclass
class DispatchReport:
    sent: int = 0
    retried: int = 0
    failed: int = 0
    skipped: int = 0  # claimed by an overlapping run first, or chat not whitelisted
    errors: int = 0  # unexpected errors (a user or a reminder that could not be processed)


@dataclass(frozen=True)
class _Due:
    """Snapshot taken when the reminder was read: the claim is conditional on it."""

    id: str
    task: str
    attempts: int
    notify_at: datetime
    due_at: datetime | None

    @classmethod
    def of(cls, reminder: Reminder) -> _Due:
        assert reminder.notify_at is not None
        return cls(
            id=reminder.id,
            task=reminder.task,
            attempts=reminder.attempts,
            notify_at=reminder.notify_at,
            due_at=reminder.due_at,
        )


def dispatch_due(
    now: datetime,
    *,
    session_factory: Callable[[], Session],
    notifier: Notifier,
    settings: Settings,
    clock: Callable[[], datetime] | None = None,
) -> DispatchReport:
    report = DispatchReport()
    read_clock = clock or (lambda: now)
    with session_factory() as session:
        user_ids = UserDirectory(session).list_user_ids()
    for user_id in user_ids:
        try:
            with session_factory() as session:
                _dispatch_user(
                    TenantRepository(session, user_id), now, read_clock, notifier, settings, report
                )
        except Exception as exc:  # noqa: BLE001 - one user never stops the others
            report.errors += 1
            log_event(
                logger,
                "reminder.user_error",
                level=logging.ERROR,
                user=hash_user_id(user_id),
                error_type=type(exc).__name__,
            )
    if report.sent or report.retried or report.failed or report.skipped or report.errors:
        log_event(
            logger,
            "reminder.dispatch",
            sent=report.sent,
            retried=report.retried,
            failed=report.failed,
            skipped=report.skipped,
            errors=report.errors,
        )
    return report


def _dispatch_user(
    repo: TenantRepository,
    now: datetime,
    clock: Callable[[], datetime],
    notifier: Notifier,
    settings: Settings,
    report: DispatchReport,
) -> None:
    due = [_Due.of(reminder) for reminder in repo.due_reminders(now)]
    if not due:
        return
    user = repo.get_user()
    if user.telegram_chat_id not in settings.allowed_chat_ids:
        # Only whitelisted chats are served; the reminder stays pending in case it is re-allowed.
        report.skipped += len(due)
        log_event(logger, "reminder.skipped_not_whitelisted", user=hash_user_id(repo.user_id))
        return
    zone = zone_or(user.timezone, settings.tz)
    for item in due:
        try:
            _deliver(repo, item, user.telegram_chat_id, zone, clock, notifier, report)
        except Exception as exc:  # noqa: BLE001 - one reminder never stops the others
            report.errors += 1
            repo.session.rollback()
            log_event(
                logger,
                "reminder.error",
                level=logging.ERROR,
                user=hash_user_id(repo.user_id),
                reminder=hash_user_id(item.id),
                error_type=type(exc).__name__,
            )


def _deliver(repo, item: _Due, chat_id: int, zone, clock, notifier, report) -> None:
    ids = {"user": hash_user_id(repo.user_id), "reminder": hash_user_id(item.id)}
    now = clock()  # earlier deliveries of this run may have taken a while
    if not repo.claim_reminder(item.id, attempts=item.attempts, lease_until=now + CLAIM_LEASE):
        report.skipped += 1
        log_event(logger, "reminder.skipped", **ids)
        return
    attempt = item.attempts + 1
    late = now - item.notify_at > LATE_AFTER
    template = LATE_REMINDER_TEXT if late else REMINDER_TEXT
    message = OutboundMessage(
        chat_id=chat_id,
        text=template.format(task=item.task, due=format_local(item.due_at or item.notify_at, zone)),
        kind="reminder",
        idempotency_key=f"reminder:{item.id}",
    )
    try:
        notifier.send(message)
    except Exception as exc:  # noqa: BLE001 - any delivery failure is a failed attempt
        _record_failure(repo, item.id, attempt, error_code(exc), clock(), report, ids)
        return
    repo.mark_reminder_sent(item.id, attempts=attempt, sent_at=clock())
    report.sent += 1
    log_event(logger, "reminder.sent", **ids, attempt=attempt, late=late)


def _record_failure(repo, reminder_id, attempt, error, now, report, ids) -> None:
    final = attempt >= MAX_ATTEMPTS
    retry_at = None if final else now + backoff(attempt)
    repo.mark_reminder_failed(reminder_id, attempts=attempt, error=error, retry_at=retry_at)
    if final:
        report.failed += 1
        log_event(
            logger, "reminder.failed", level=logging.ERROR, **ids, attempts=attempt, error=error
        )
    else:
        report.retried += 1
        log_event(
            logger,
            "reminder.retry",
            level=logging.WARNING,
            **ids,
            attempt=attempt,
            error=error,
            retry_in_s=int(backoff(attempt).total_seconds()),
        )

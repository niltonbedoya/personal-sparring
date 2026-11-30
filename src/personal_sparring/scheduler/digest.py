"""Weekly digest (D8, S10).

A deterministic template (no LLM): active fronts by weight, pending chronicle proposals,
reminders due in the next 7 days and reminders that could not be delivered (last 14
days). Every user gets one digest per ISO week of their timezone, recorded in
`DigestRun` only after successful delivery; a user with nothing to report still gets a
short one, so silence never hides a broken channel. Idempotency key
`digest:<user id>:<period>`. One failing user never stops the others.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from sqlmodel import Session

from personal_sparring.config import Settings
from personal_sparring.domain.models import ConversationState, FrontWeight, ReminderStatus
from personal_sparring.notifier import Notifier, OutboundMessage
from personal_sparring.observability.logging import hash_user_id, log_event
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from personal_sparring.scheduler.dates import format_local, iso_week_key, zone_or
from personal_sparring.scheduler.reminders import error_code

logger = logging.getLogger("personal_sparring.scheduler")

UPCOMING_WINDOW = timedelta(days=7)
FAILED_WINDOW = timedelta(days=14)
SECTION_LIMIT = 10
ITEM_MAX_CHARS = 120

DIGEST_TITLE = "📊 Tu resumen semanal ({period})"
EMPTY_DIGEST_TEXT = (
    DIGEST_TITLE + "\n\nSemana sin frentes activos, propuestas de bitácora ni "
    "recordatorios pendientes. Cuando quieras, cuéntame qué tienes entre manos."
)
_WEIGHTS = {
    FrontWeight.HIGH: "alto",
    FrontWeight.MEDIUM: "medio",
    FrontWeight.LOW: "bajo",
    FrontWeight.UNKNOWN: "sin definir",
}
_WEIGHT_ORDER = list(_WEIGHTS)


@dataclass
class DigestReport:
    sent: int = 0
    skipped: int = 0  # already delivered this period
    failed: int = 0  # delivery failed: not recorded, retried by a later run
    errors: int = 0  # unexpected error while building a user's digest


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= ITEM_MAX_CHARS else text[: ITEM_MAX_CHARS - 1] + "…"


def _capped(items: list[str]) -> list[str]:
    lines = [f"• {item}" for item in items[:SECTION_LIMIT]]
    if len(items) > SECTION_LIMIT:
        lines.append(f"… y {len(items) - SECTION_LIMIT} más")
    return lines


def render_digest(repo: TenantRepository, *, now: datetime, zone: ZoneInfo, period: str) -> str:
    fronts = sorted(
        (f for f in repo.list_fronts() if f.weight in _WEIGHTS),
        key=lambda f: (_WEIGHT_ORDER.index(f.weight), f.name_key),
    )
    front_items = [
        f"{_short(f.name)} — peso {_WEIGHTS[f.weight]}"
        + (f" · {_short(f.status)}" if f.status.strip() else "")
        for f in fronts
    ]
    proposals = sorted(repo.pending_proposals(), key=lambda p: p.created_at)
    proposal_items = [_short(p.title) for p in proposals]
    upcoming = [
        r
        for r in repo.pending_reminders()
        if r.due_at is not None and now < r.due_at <= now + UPCOMING_WINDOW
    ]
    upcoming_items = [
        f"{format_local(r.due_at, zone, now=now)} — {_short(r.task)}" for r in upcoming
    ]
    failed = [
        r
        for r in repo.list_reminders([ReminderStatus.FAILED])
        if r.notify_at is not None and r.notify_at >= now - FAILED_WINDOW
    ]
    failed.sort(key=lambda r: r.notify_at)
    failed_items = [
        f"{format_local(r.due_at or r.notify_at, zone, now=now)} — {_short(r.task)}" for r in failed
    ]
    if not (front_items or proposal_items or upcoming_items or failed_items):
        return EMPTY_DIGEST_TEXT.format(period=period)
    lines = [DIGEST_TITLE.format(period=period), "", "⚖️ Frentes activos por peso:"]
    lines += _capped(front_items) or ["• Sin frentes activos."]
    lines += ["", "📓 Propuestas de bitácora pendientes:"]
    lines += _capped(proposal_items) or ["• Ninguna."]
    lines += ["", "⏰ Próximos 7 días:"]
    lines += _capped(upcoming_items) or ["• Nada programado."]
    if failed_items:
        lines += ["", "⚠️ Recordatorios que no pude entregar:", *_capped(failed_items)]
    return "\n".join(lines)


def send_weekly_digests(
    now: datetime,
    *,
    session_factory: Callable[[], Session],
    notifier: Notifier,
    settings: Settings,
    period_of: datetime | None = None,
) -> DigestReport:
    """Send this period's digest to every user that has not received it yet.

    `period_of` pins the period for retries of an earlier run (a retry after midnight
    on Sunday must not count as the next week's digest).
    """
    report = DigestReport()
    with session_factory() as session:
        user_ids = UserDirectory(session).list_user_ids()
    for user_id in user_ids:
        try:
            with session_factory() as session:
                _send_one(
                    TenantRepository(session, user_id),
                    now,
                    period_of or now,
                    notifier,
                    settings,
                    report,
                )
        except Exception as exc:  # noqa: BLE001 - one user never stops the others
            report.errors += 1
            log_event(
                logger,
                "digest.user_error",
                level=logging.ERROR,
                user=hash_user_id(user_id),
                error_type=type(exc).__name__,
            )
    log_event(
        logger,
        "digest.run",
        sent=report.sent,
        skipped=report.skipped,
        failed=report.failed,
        errors=report.errors,
    )
    return report


def _send_one(repo, now, period_of, notifier, settings, report: DigestReport) -> None:
    user = repo.get_user()
    if user.telegram_chat_id not in settings.allowed_chat_ids:
        report.skipped += 1
        log_event(logger, "digest.skipped_not_whitelisted", user=hash_user_id(repo.user_id))
        return
    if user.state == ConversationState.ONBOARDING:
        report.skipped += 1  # nothing to summarize yet
        return
    zone = zone_or(user.timezone, settings.tz)
    period = iso_week_key(period_of, zone)
    if repo.has_digest(period):
        report.skipped += 1
        return
    message = OutboundMessage(
        chat_id=user.telegram_chat_id,
        text=render_digest(repo, now=now, zone=zone, period=period),
        kind="digest",
        idempotency_key=f"digest:{repo.user_id}:{period}",
    )
    ids = {"user": hash_user_id(repo.user_id), "period": period}
    try:
        notifier.send(message)
    except Exception as exc:  # noqa: BLE001 - not recorded: a later run retries it
        report.failed += 1
        log_event(logger, "digest.failed", level=logging.ERROR, **ids, error=error_code(exc))
        return
    repo.record_digest(period, sent_at=now)
    report.sent += 1
    log_event(logger, "digest.sent", **ids)

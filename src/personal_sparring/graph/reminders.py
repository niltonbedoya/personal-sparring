"""Reminder node logic (D7, S9): extraction, deterministic validation and storage.

The LLM only reads the request (purpose "reminder", D2 reminder context: timezone and
local now, plus the fenced current message). Every date is validated here: no date ->
ask when (stored as `awaiting_time`); a date without a time -> ask the time (the date is
kept); past -> refused; the notice defaults to one hour before and never lies in the past.
Replies are deterministic (`reminder/static`) and never audited. Stored times are UTC.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from personal_sparring.domain.models import Reminder, ReminderStatus
from personal_sparring.graph import audit, replies
from personal_sparring.graph.context import build_reminder_context, truncate
from personal_sparring.graph.prompts import REMINDER_SYSTEM_PROMPT, neutralize_tags
from personal_sparring.graph.routing import normalize_word, structured_or_none
from personal_sparring.graph.schemas import ReminderExtraction
from personal_sparring.llm.base import LLMClient
from personal_sparring.persistence.repositories import CancelOutcome, TenantRepository
from personal_sparring.scheduler.dates import (
    format_local,
    format_local_date,
    local_today,
    to_utc,
    zone_or,
)

TASK_MAX_CHARS = 200
DEFAULT_NOTICE = timedelta(hours=1)
LATE_NOTICE = timedelta(minutes=1)
# Follow-ups that still leave the reminder without a usable date before it is dropped,
# so a user is never trapped in the reminder route (D1 rule 5).
MAX_FOLLOW_UPS = 3
CANCEL_WORDS = frozenset({"cancelar", "cancela", "olvidalo", "dejalo", "nada", "no"})
_DATE_ONLY_LENGTH = len("YYYY-MM-DD")
LIST_LIMIT = 20
LIST_TASK_MAX_CHARS = 60  # keeps a full list under Telegram's 4096 characters
CODE_LENGTH = 6  # `/recordatorios` shows the first 6 hex characters of the id
CODE_PATTERN = re.compile(r"[0-9a-f]{4,32}")


class InvalidExtraction(ValueError):
    """The model answered, but a field cannot be used (unparseable or negative)."""


@dataclass(frozen=True)
class Plan:
    kind: Literal["scheduled", "ask_date", "ask_time", "past"]
    due_at: datetime | None = None
    notify_at: datetime | None = None
    day: date | None = None
    when: str = ""


def clean_task(task: str) -> str:
    """The task as stored and echoed, or "" when unusable: fence tags are neutralized and
    a task that quotes the system prompts (unaudited LLM output) is refused."""
    cleaned = truncate(" ".join(neutralize_tags(task).split()), TASK_MAX_CHARS)
    return "" if audit.has_leakage(cleaned) else cleaned


def _parse_local(value: str, zone: ZoneInfo) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as exc:
        raise InvalidExtraction("unparseable date") from exc
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(zone).replace(tzinfo=None)
    return parsed.replace(second=0, microsecond=0)


def plan(
    extraction: ReminderExtraction,
    *,
    zone: ZoneInfo,
    now: datetime,
    known_day: date | None = None,
) -> Plan:
    """Deterministic validation of an extraction (raises `InvalidExtraction`, or
    `OverflowError` for dates that do not fit in the user's timezone)."""
    raw_due = (extraction.due_local or "").strip()
    if not raw_due:
        return Plan("ask_time", day=known_day) if known_day else Plan("ask_date")
    due_local = _parse_local(raw_due, zone)
    if not extraction.has_time or len(raw_due) <= _DATE_ONLY_LENGTH:
        day = due_local.date()
        if day < local_today(now, zone):
            return Plan("past", when=format_local_date(day, now=now, zone=zone))
        return Plan("ask_time", day=day)
    due_at = to_utc(due_local, zone)
    if due_at <= now:
        return Plan("past", when=format_local(due_at, zone, now=now))
    notify_at = _notice(extraction, due_at, zone)
    notify_at = min(notify_at, due_at)
    if notify_at <= now:
        notify_at = min(now + LATE_NOTICE, due_at)
    return Plan("scheduled", due_at=due_at, notify_at=notify_at)


def _notice(extraction: ReminderExtraction, due_at: datetime, zone: ZoneInfo) -> datetime:
    if extraction.notify_local and extraction.notify_local.strip():
        return to_utc(_parse_local(extraction.notify_local, zone), zone)
    if extraction.notify_offset_minutes is not None:
        if extraction.notify_offset_minutes < 0:
            raise InvalidExtraction("negative offset")
        return due_at - timedelta(minutes=extraction.notify_offset_minutes)
    return due_at - DEFAULT_NOTICE


# --------------------------------------------------------------------------- node API
class ReminderFlow:
    def __init__(self, session_factory, llm: LLMClient, user_id: str, *, now, fallback_zone):
        self.session_factory = session_factory
        self.llm = llm
        self.user_id = user_id
        self.now: datetime = now
        self.fallback_zone: ZoneInfo = fallback_zone

    def _zone(self, repo: TenantRepository) -> ZoneInfo:
        return zone_or(repo.get_user().timezone, self.fallback_zone)

    def _extract(self, text: str, extra: dict) -> ReminderExtraction | None:
        """One provider call (plus one repair on invalid output); provider failures
        propagate so the runner answers with its fallback."""
        with self.session_factory() as session:
            context = build_reminder_context(TenantRepository(session, self.user_id), now=self.now)
        if extra:
            context = dataclasses.replace(context, data={**context.data, **extra})
        messages = context.to_messages(REMINDER_SYSTEM_PROMPT, text)
        return structured_or_none(self.llm, messages, ReminderExtraction, purpose="reminder")

    # ------------------------------------------------------------------ new request
    def request(self, text: str) -> str:
        extraction = self._extract(text, {})
        if extraction is None:
            return replies.REMINDER_REPHRASE_REPLY
        return self._new_request(extraction)

    def _new_request(self, extraction: ReminderExtraction) -> str:
        task = clean_task(extraction.task)
        if not task:
            return replies.REMINDER_REPHRASE_REPLY
        with self.session_factory() as session:
            repo = TenantRepository(session, self.user_id)
            zone = self._zone(repo)
            try:
                result = plan(extraction, zone=zone, now=self.now)
            except (InvalidExtraction, OverflowError):
                return replies.REMINDER_REPHRASE_REPLY
            if result.kind == "past":
                return replies.REMINDER_PAST.format(when=result.when, task=task)
            if result.kind == "scheduled":
                repo.create_reminder(task=task, due_at=result.due_at, notify_at=result.notify_at)
                return self._scheduled_reply(task, result, zone)
            # Only one reminder waits for its time: older ones are superseded.
            for old in repo.list_reminders([ReminderStatus.AWAITING_TIME]):
                old.status = ReminderStatus.CANCELLED
                repo.save_reminder(old)
            repo.create_reminder(
                task=task,
                due_at=to_utc(datetime.combine(result.day, datetime.min.time()), zone)
                if result.day
                else None,
                notify_at=None,
                status=ReminderStatus.AWAITING_TIME,
            )
            return self._ask_reply(task, result, zone)

    # ------------------------------------------------------------------- follow-up
    def follow_up(self, text: str) -> str:
        with self.session_factory() as session:
            repo = TenantRepository(session, self.user_id)
            waiting = repo.list_reminders([ReminderStatus.AWAITING_TIME])
            if not waiting:
                return replies.REMINDER_REPHRASE_REPLY
            reminder = waiting[-1]
            task, zone = reminder.task, self._zone(repo)
            known_day = reminder.due_at.astimezone(zone).date() if reminder.due_at else None
            if normalize_word(text) in CANCEL_WORDS:
                self._close(repo, reminder, ReminderStatus.CANCELLED)
                return replies.REMINDER_DROPPED.format(task=task)
        extra = {"pending_task": task}
        if known_day:
            extra["known_date"] = known_day.isoformat()
        extraction = self._extract(text, extra)
        if extraction is None:
            return replies.REMINDER_REPHRASE_REPLY
        if extraction.new_task:
            return self._replace_awaiting(reminder.id, task, extraction, zone)
        try:
            result = plan(extraction, zone=zone, now=self.now, known_day=known_day)
        except (InvalidExtraction, OverflowError):
            return replies.REMINDER_REPHRASE_REPLY
        with self.session_factory() as session:
            repo = TenantRepository(session, self.user_id)
            reminder = repo.get_reminder(reminder.id)
            if reminder is None or reminder.status != ReminderStatus.AWAITING_TIME:
                return replies.REMINDER_REPHRASE_REPLY
            if result.kind == "scheduled":
                reminder.due_at = result.due_at
                reminder.notify_at = result.notify_at
                reminder.status = ReminderStatus.PENDING
                reminder.attempts = 0
                reminder.next_attempt_at = None
                repo.save_reminder(reminder)
                return self._scheduled_reply(task, result, zone)
            reminder.attempts += 1
            if reminder.attempts >= MAX_FOLLOW_UPS:
                self._close(repo, reminder, ReminderStatus.CANCELLED)
                return replies.REMINDER_GIVEN_UP.format(task=task)
            if result.kind == "ask_time" and result.day:
                reminder.due_at = to_utc(datetime.combine(result.day, datetime.min.time()), zone)
            repo.save_reminder(reminder)
            if result.kind == "past":
                return replies.REMINDER_PAST.format(when=result.when, task=task)
            return self._ask_reply(task, result, zone)

    def _replace_awaiting(
        self, awaiting_id: str, old_task: str, extraction: ReminderExtraction, zone: ZoneInfo
    ) -> str:
        """The message is a different reminder request, not the answer: drop the awaiting
        reminder and handle the new one, saying so. Unusable output changes nothing."""
        if not clean_task(extraction.task):
            return replies.REMINDER_REPHRASE_REPLY
        try:
            plan(extraction, zone=zone, now=self.now)
        except (InvalidExtraction, OverflowError):
            return replies.REMINDER_REPHRASE_REPLY
        with self.session_factory() as session:
            repo = TenantRepository(session, self.user_id)
            reminder = repo.get_reminder(awaiting_id)
            if reminder is not None and reminder.status == ReminderStatus.AWAITING_TIME:
                self._close(repo, reminder, ReminderStatus.CANCELLED)
        superseded = replies.REMINDER_SUPERSEDED.format(task=old_task)
        return f"{superseded}\n{self._new_request(extraction)}"

    # -------------------------------------------------------- /recordatorios, /cancelar
    def list_pending(self) -> str:
        with self.session_factory() as session:
            repo = TenantRepository(session, self.user_id)
            zone = self._zone(repo)
            pending = repo.pending_reminders()
        if not pending:
            return replies.REMINDERS_EMPTY_REPLY
        lines = [replies.REMINDERS_LIST_HEADER]
        for reminder in pending[:LIST_LIMIT]:
            lines.append(
                replies.REMINDERS_LIST_ITEM.format(
                    code=reminder.id[:CODE_LENGTH],
                    task=truncate(reminder.task, LIST_TASK_MAX_CHARS),
                    due=self._when(reminder.due_at or reminder.notify_at, zone),
                    notify=self._when(reminder.notify_at, zone),
                )
            )
        if len(pending) > LIST_LIMIT:
            lines.append(replies.REMINDERS_LIST_MORE.format(count=len(pending) - LIST_LIMIT))
        lines += ["", replies.REMINDERS_LIST_FOOTER.format(code=pending[0].id[:CODE_LENGTH])]
        return "\n".join(lines)

    def cancel(self, text: str) -> str:
        """`/cancelar <código>` cancels the pending reminder whose id starts with the code
        shown by `/recordatorios` (stable, unlike a position); without a code it drops the
        reminder waiting for its time, if any. Nothing changes on an unknown, ambiguous or
        in-flight code."""
        parts = text.split(maxsplit=1)
        argument = parts[1].strip().casefold() if len(parts) > 1 else ""
        with self.session_factory() as session:
            repo = TenantRepository(session, self.user_id)
            if not argument:
                waiting = repo.list_reminders([ReminderStatus.AWAITING_TIME])
                outcome = repo.cancel_reminder(waiting[-1].id, now=self.now) if waiting else None
                if outcome is CancelOutcome.CANCELLED:
                    return replies.REMINDER_DROPPED.format(task=waiting[-1].task)
                return replies.REMINDER_CANCEL_USAGE_REPLY
            if not CODE_PATTERN.fullmatch(argument):
                return replies.REMINDER_CANCEL_USAGE_REPLY
            matches = repo.find_reminders(argument, [ReminderStatus.PENDING])
            if len(matches) > 1:
                return replies.REMINDER_CANCEL_AMBIGUOUS_REPLY
            if not matches:
                return replies.REMINDER_CANCEL_NOT_FOUND_REPLY
            target = matches[0]
            outcome = repo.cancel_reminder(target.id, now=self.now)
            if outcome is CancelOutcome.IN_FLIGHT:
                return replies.REMINDER_CANCEL_IN_FLIGHT_REPLY
            if outcome is CancelOutcome.GONE:  # sent or cancelled meanwhile
                return replies.REMINDER_CANCEL_NOT_FOUND_REPLY
            return replies.REMINDER_CANCELLED.format(task=target.task)

    # -------------------------------------------------------------------- helpers
    def _when(self, value: datetime | None, zone: ZoneInfo) -> str:
        return format_local(value, zone, now=self.now) if value else "—"

    @staticmethod
    def _close(repo: TenantRepository, reminder: Reminder, status: ReminderStatus) -> None:
        reminder.status = status
        repo.save_reminder(reminder)

    def _scheduled_reply(self, task: str, result: Plan, zone: ZoneInfo) -> str:
        assert result.due_at is not None and result.notify_at is not None
        return replies.REMINDER_SCHEDULED.format(
            task=task,
            due=format_local(result.due_at, zone, now=self.now),
            notify=format_local(result.notify_at, zone, now=self.now),
        )

    def _ask_reply(self, task: str, result: Plan, zone: ZoneInfo) -> str:
        if result.kind == "ask_time" and result.day:
            day = format_local_date(result.day, now=self.now, zone=zone)
            return replies.REMINDER_ASK_TIME.format(date=day, task=task)
        return replies.REMINDER_ASK_DATE.format(task=task)

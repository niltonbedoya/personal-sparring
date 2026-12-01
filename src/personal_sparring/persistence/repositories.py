"""Repositories.

`TenantRepository` is bound to one `user_id` at construction and adds that filter to
EVERY query (OWASP A01 — tenant isolation is enforced here, never by callers).
`UserDirectory` is the only identity-level entry point (lookup by channel id).

Chronicle invariant: entries are only created by `approve_proposal` (explicit user
approval) or `import_chronicle_entry` (explicit user import of their own profile).
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import and_, func, not_, or_, update
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, col, select

from personal_sparring.domain.clock import ensure_utc, utcnow
from personal_sparring.domain.models import (
    ActiveFront,
    ChronicleCategory,
    ChronicleEntry,
    ChronicleProposal,
    ConversationLog,
    ConversationState,
    DigestRun,
    FrontWeight,
    MemoryCursor,
    MemoryDomain,
    MemoryItem,
    MemoryKind,
    MemoryStatus,
    ProposalStatus,
    Reminder,
    ReminderStatus,
    User,
    UserProfile,
)

# `Reminder.last_error` while a dispatch run holds the claim: a claimed reminder with an
# unexpired lease is being delivered and can no longer be cancelled.
DELIVERY_IN_FLIGHT = "in_flight"


class CancelOutcome(StrEnum):
    CANCELLED = "cancelled"
    IN_FLIGHT = "in_flight"  # claimed by the dispatcher and its lease has not expired
    GONE = "gone"  # sent, failed, cancelled, unknown or another user's


class NotFoundError(LookupError):
    """Raised when a record does not exist for the bound tenant."""


def front_key(name: str) -> str:
    return " ".join(name.casefold().split())


def _conversational(assistant_nodes: Collection[str]):
    """Untagged user messages that are not commands (tagged ones, e.g. onboarding
    answers, are profile data) and assistant replies from `assistant_nodes`."""
    is_user_text = and_(
        col(ConversationLog.role) == "user",
        col(ConversationLog.node).is_(None),
        not_(func.ltrim(col(ConversationLog.content)).startswith("/")),
    )
    is_assistant_reply = and_(
        col(ConversationLog.role) == "assistant",
        col(ConversationLog.node).in_(list(assistant_nodes)),
    )
    return or_(is_user_text, is_assistant_reply)


class UserDirectory:
    def __init__(self, session: Session) -> None:
        self.session = session

    def get_by_chat_id(self, chat_id: int) -> User | None:
        return self.session.exec(select(User).where(User.telegram_chat_id == chat_id)).first()

    def create_for_chat(
        self, chat_id: int, *, display_name: str = "", timezone: str = "Europe/Madrid"
    ) -> User:
        user = User(telegram_chat_id=chat_id, display_name=display_name, timezone=timezone)
        self.session.add(user)
        try:
            self.session.commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ValueError("chat id already registered") from exc
        self.session.refresh(user)
        return user

    def get_or_create(self, chat_id: int, *, display_name: str = "", timezone: str) -> User:
        return self.get_by_chat_id(chat_id) or self.create_for_chat(
            chat_id, display_name=display_name, timezone=timezone
        )

    def list_user_ids(self) -> list[str]:
        return list(self.session.exec(select(User.id)).all())


class TenantRepository:
    """`autocommit=False` lets a caller group several writes in one transaction
    (the caller then commits or rolls back)."""

    def __init__(self, session: Session, user_id: str, *, autocommit: bool = True) -> None:
        if not user_id:
            raise ValueError("user_id is required")
        self.session = session
        self.user_id = user_id
        self.autocommit = autocommit

    # ------------------------------------------------------------------ helpers
    def _commit(self) -> None:
        if self.autocommit:
            self.session.commit()
        else:
            self.session.flush()

    def _save(self, obj: Any) -> Any:
        self.session.add(obj)
        self._commit()
        self.session.refresh(obj)
        return obj

    def _owned(self, model: type, record_id: Any) -> Any | None:
        stmt = select(model).where(model.id == record_id, model.user_id == self.user_id)
        return self.session.exec(stmt).first()

    # --------------------------------------------------------------------- user
    def get_user(self) -> User:
        user = self.session.exec(select(User).where(User.id == self.user_id)).first()
        if user is None:
            raise NotFoundError("user")
        return user

    def set_state(self, state: ConversationState) -> User:
        user = self.get_user()
        user.state = state
        return self._save(user)

    def rename(self, display_name: str) -> User:
        user = self.get_user()
        user.display_name = display_name
        return self._save(user)

    def set_onboarding_step(self, step: int) -> User:
        user = self.get_user()
        user.onboarding_step = step
        return self._save(user)

    # ------------------------------------------------------------------ profile
    def get_profile(self) -> UserProfile | None:
        stmt = select(UserProfile).where(UserProfile.user_id == self.user_id)
        return self.session.exec(stmt).first()

    def upsert_profile(self, **fields: Any) -> UserProfile:
        profile = self.get_profile() or UserProfile(user_id=self.user_id)
        allowed = set(UserProfile.model_fields) - {"id", "user_id", "updated_at"}
        for key, value in fields.items():
            if key not in allowed:
                raise ValueError(f"unknown profile field: {key}")
            setattr(profile, key, value)
        profile.updated_at = utcnow()
        return self._save(profile)

    # ------------------------------------------------------------------- fronts
    def list_fronts(self) -> list[ActiveFront]:
        stmt = (
            select(ActiveFront)
            .where(ActiveFront.user_id == self.user_id)
            .order_by(col(ActiveFront.name_key))
        )
        return list(self.session.exec(stmt).all())

    def get_front(self, front_id: str) -> ActiveFront | None:
        return self._owned(ActiveFront, front_id)

    def find_front(self, name: str) -> ActiveFront | None:
        stmt = select(ActiveFront).where(
            ActiveFront.user_id == self.user_id, ActiveFront.name_key == front_key(name)
        )
        return self.session.exec(stmt).first()

    def upsert_front(
        self,
        name: str,
        *,
        status: str | None = None,
        weight: FrontWeight | None = None,
        next_milestone: str | None = None,
        notes: str | None = None,
    ) -> ActiveFront:
        clean_name = " ".join(name.split())
        if not clean_name:
            raise ValueError("front name is required")
        front = self.find_front(clean_name) or ActiveFront(
            user_id=self.user_id, name=clean_name, name_key=front_key(clean_name)
        )
        if status is not None:
            front.status = status
        if weight is not None:
            front.weight = weight
        if next_milestone is not None:
            front.next_milestone = next_milestone
        if notes is not None:
            front.notes = notes
        front.updated_at = utcnow()
        return self._save(front)

    def delete_fronts(self) -> None:
        for front in self.list_fronts():
            self.session.delete(front)
        self._commit()

    # --------------------------------------------------------------------- logs
    def add_log(self, role: str, content: str, *, node: str | None = None) -> ConversationLog:
        return self._save(
            ConversationLog(user_id=self.user_id, role=role, content=content, node=node)
        )

    def recent_logs(self, limit: int) -> list[ConversationLog]:
        stmt = (
            select(ConversationLog)
            .where(ConversationLog.user_id == self.user_id)
            .order_by(col(ConversationLog.id).desc())
            .limit(limit)
        )
        return list(reversed(self.session.exec(stmt).all()))

    def recent_conversation(
        self, limit: int, *, assistant_nodes: Collection[str]
    ) -> list[ConversationLog]:
        """Last `limit` conversational logs, oldest first: untagged user messages that are
        not commands (tagged ones, e.g. onboarding answers, are profile data), and assistant
        replies whose `node` is one of `assistant_nodes`."""
        stmt = (
            select(ConversationLog)
            .where(ConversationLog.user_id == self.user_id, _conversational(assistant_nodes))
            .order_by(col(ConversationLog.id).desc())
            .limit(limit)
        )
        return list(reversed(self.session.exec(stmt).all()))

    def conversation_after(
        self, log_id: int, limit: int, *, assistant_nodes: Collection[str]
    ) -> list[ConversationLog]:
        """The first `limit` conversational logs with an id above `log_id`, oldest first."""
        stmt = (
            select(ConversationLog)
            .where(
                ConversationLog.user_id == self.user_id,
                col(ConversationLog.id) > log_id,
                _conversational(assistant_nodes),
            )
            .order_by(col(ConversationLog.id))
            .limit(limit)
        )
        return list(self.session.exec(stmt).all())

    # ------------------------------------------------------------------- memory
    def memory_cursor(self) -> int:
        cursor = self.session.get(MemoryCursor, self.user_id)
        return cursor.last_log_id if cursor is not None else 0

    def set_memory_cursor(self, log_id: int) -> None:
        cursor = self.session.get(MemoryCursor, self.user_id) or MemoryCursor(user_id=self.user_id)
        cursor.last_log_id = max(cursor.last_log_id, log_id)
        cursor.updated_at = utcnow()
        self._save(cursor)

    def add_memory_item(
        self,
        *,
        domain: MemoryDomain,
        kind: MemoryKind,
        title: str,
        detail: str = "",
        front_id: str | None = None,
        person: str | None = None,
        related_id: str | None = None,
    ) -> MemoryItem:
        status = MemoryStatus.OPEN if kind == MemoryKind.PENDING else MemoryStatus.NONE
        return self._save(
            MemoryItem(
                user_id=self.user_id,
                domain=domain,
                kind=kind,
                title=title,
                detail=detail,
                status=status,
                front_id=front_id if domain == MemoryDomain.WORK else None,
                person=person if domain == MemoryDomain.PERSONAL else None,
                related_id=related_id,
            )
        )

    def get_memory_item(self, item_id: str) -> MemoryItem | None:
        return self._owned(MemoryItem, item_id)

    def list_memory(
        self,
        *,
        domain: MemoryDomain | None = None,
        kinds: Sequence[MemoryKind] | None = None,
        status: MemoryStatus | None = None,
        limit: int | None = None,
    ) -> list[MemoryItem]:
        """This user's memory items, newest first."""
        stmt = select(MemoryItem).where(MemoryItem.user_id == self.user_id)
        if domain is not None:
            stmt = stmt.where(MemoryItem.domain == domain)
        if kinds:
            stmt = stmt.where(col(MemoryItem.kind).in_(list(kinds)))
        if status is not None:
            stmt = stmt.where(MemoryItem.status == status)
        stmt = stmt.order_by(col(MemoryItem.updated_at).desc(), col(MemoryItem.id))
        if limit is not None:
            stmt = stmt.limit(limit)
        return list(self.session.exec(stmt).all())

    def find_memory_items(self, id_prefix: str) -> list[MemoryItem]:
        """This user's items whose id starts with `id_prefix` (the `/hecho` code)."""
        stmt = select(MemoryItem).where(
            MemoryItem.user_id == self.user_id,
            col(MemoryItem.id).startswith(id_prefix, autoescape=True),
        )
        return list(self.session.exec(stmt).all())

    def complete_pending(self, item_id: str) -> MemoryItem | None:
        """Mark one of this user's open pending items as done (None if not one)."""
        item = self.get_memory_item(item_id)
        if item is None or item.kind != MemoryKind.PENDING or item.status != MemoryStatus.OPEN:
            return None
        item.status = MemoryStatus.DONE
        item.updated_at = utcnow()
        return self._save(item)

    def delete_memory_item(self, item_id: str) -> bool:
        item = self.get_memory_item(item_id)
        if item is None:
            return False
        self._unlink_memory([item.id])
        self.session.delete(item)
        self._commit()
        return True

    def delete_memory(self) -> int:
        """Forget every memory item of this user (the cursor stays: nothing is re-read)."""
        items = self.list_memory()
        for item in items:
            self.session.delete(item)
        self._commit()
        return len(items)

    def _unlink_memory(self, item_ids: list[str]) -> None:
        self.session.execute(
            update(MemoryItem)
            .where(
                col(MemoryItem.user_id) == self.user_id,
                col(MemoryItem.related_id).in_(item_ids),
            )
            .values(related_id=None)
        )

    # ---------------------------------------------------------------- chronicle
    def create_proposal(
        self,
        *,
        category: ChronicleCategory,
        title: str,
        summary: str,
        learning: str = "",
        criterion: str = "",
        person: str | None = None,
        period: str = "",
    ) -> ChronicleProposal:
        return self._save(
            ChronicleProposal(
                user_id=self.user_id,
                category=category,
                title=title,
                summary=summary,
                learning=learning,
                criterion=criterion,
                person=person,
                period=period or utcnow().strftime("%Y-%m"),
            )
        )

    def get_proposal(self, proposal_id: str) -> ChronicleProposal | None:
        return self._owned(ChronicleProposal, proposal_id)

    def pending_proposals(self) -> list[ChronicleProposal]:
        stmt = select(ChronicleProposal).where(
            ChronicleProposal.user_id == self.user_id,
            ChronicleProposal.status == ProposalStatus.PENDING,
        )
        return list(self.session.exec(stmt).all())

    def _pending_or_raise(self, proposal_id: str) -> ChronicleProposal:
        proposal = self.get_proposal(proposal_id)
        if proposal is None:
            raise NotFoundError("proposal")
        if proposal.status != ProposalStatus.PENDING:
            raise ValueError(f"proposal already {proposal.status.value}")
        return proposal

    def _resolve(self, proposal_id: str, status: ProposalStatus) -> ChronicleProposal:
        """Atomically move a PENDING proposal to `status` (guards against double taps)."""
        proposal = self._pending_or_raise(proposal_id)
        result = self.session.execute(
            update(ChronicleProposal)
            .where(
                col(ChronicleProposal.id) == proposal_id,
                col(ChronicleProposal.user_id) == self.user_id,
                col(ChronicleProposal.status) == ProposalStatus.PENDING,
            )
            .values(status=status, resolved_at=utcnow())
        )
        if result.rowcount != 1:
            self.session.rollback()
            raise ValueError("proposal already resolved")
        return proposal

    def approve_proposal(self, proposal_id: str) -> ChronicleEntry:
        proposal = self._resolve(proposal_id, ProposalStatus.APPROVED)
        entry = ChronicleEntry(
            user_id=self.user_id,
            category=proposal.category,
            period=proposal.period,
            title=proposal.title,
            summary=proposal.summary,
            learning=proposal.learning,
            criterion=proposal.criterion,
            person=proposal.person,
            source="conversation",
            proposal_id=proposal.id,
        )
        self.session.add(entry)
        try:
            self._commit()
        except IntegrityError as exc:
            self.session.rollback()
            raise ValueError("proposal already approved") from exc
        self.session.refresh(entry)
        self.session.refresh(proposal)
        return entry

    def discard_proposal(self, proposal_id: str) -> ChronicleProposal:
        proposal = self._resolve(proposal_id, ProposalStatus.DISCARDED)
        self._commit()
        self.session.refresh(proposal)
        return proposal

    def import_chronicle_entry(
        self,
        *,
        category: ChronicleCategory,
        title: str,
        summary: str,
        criterion: str = "",
        learning: str = "",
        person: str | None = None,
        period: str = "",
    ) -> ChronicleEntry:
        """Explicit import of the user's own profile file (user-initiated approval)."""
        return self._save(
            ChronicleEntry(
                user_id=self.user_id,
                category=category,
                title=title,
                summary=summary,
                criterion=criterion,
                learning=learning,
                person=person,
                period=period,
                source="import",
            )
        )

    def list_chronicle(self, category: ChronicleCategory | None = None) -> list[ChronicleEntry]:
        stmt = select(ChronicleEntry).where(ChronicleEntry.user_id == self.user_id)
        if category is not None:
            stmt = stmt.where(ChronicleEntry.category == category)
        return list(self.session.exec(stmt.order_by(col(ChronicleEntry.created_at))).all())

    def recent_chronicle(self, category: ChronicleCategory, limit: int) -> list[ChronicleEntry]:
        """The `limit` most recent entries of `category`, oldest first."""
        stmt = (
            select(ChronicleEntry)
            .where(ChronicleEntry.user_id == self.user_id, ChronicleEntry.category == category)
            .order_by(col(ChronicleEntry.created_at).desc(), col(ChronicleEntry.id).desc())
            .limit(limit)
        )
        return list(reversed(self.session.exec(stmt).all()))

    def delete_imported_chronicle(self) -> None:
        stmt = select(ChronicleEntry).where(
            ChronicleEntry.user_id == self.user_id, ChronicleEntry.source == "import"
        )
        for entry in self.session.exec(stmt).all():
            self.session.delete(entry)
        self._commit()

    # ---------------------------------------------------------------- reminders
    def create_reminder(
        self,
        *,
        task: str,
        due_at: datetime | None,
        notify_at: datetime | None,
        status: ReminderStatus = ReminderStatus.PENDING,
    ) -> Reminder:
        return self._save(
            Reminder(
                user_id=self.user_id,
                task=task,
                due_at=ensure_utc(due_at) if due_at else None,
                notify_at=ensure_utc(notify_at) if notify_at else None,
                status=status,
            )
        )

    def get_reminder(self, reminder_id: str) -> Reminder | None:
        return self._owned(Reminder, reminder_id)

    def list_reminders(self, statuses: Sequence[ReminderStatus] | None = None) -> list[Reminder]:
        stmt = select(Reminder).where(Reminder.user_id == self.user_id)
        if statuses:
            stmt = stmt.where(col(Reminder.status).in_(list(statuses)))
        return list(self.session.exec(stmt.order_by(col(Reminder.created_at))).all())

    def pending_reminders(self) -> list[Reminder]:
        """PENDING reminders by due time (the order `/recordatorios` numbers them)."""
        stmt = (
            select(Reminder)
            .where(Reminder.user_id == self.user_id, Reminder.status == ReminderStatus.PENDING)
            .order_by(col(Reminder.due_at), col(Reminder.notify_at), col(Reminder.created_at))
        )
        return list(self.session.exec(stmt).all())

    def find_reminders(self, id_prefix: str, statuses: Sequence[ReminderStatus]) -> list[Reminder]:
        """This user's reminders whose id starts with `id_prefix` (the `/cancelar` code)."""
        stmt = select(Reminder).where(
            Reminder.user_id == self.user_id,
            col(Reminder.id).startswith(id_prefix, autoescape=True),
            col(Reminder.status).in_(list(statuses)),
        )
        return list(self.session.exec(stmt).all())

    def cancel_reminder(self, reminder_id: str, *, now: datetime) -> CancelOutcome:
        """Conditionally cancel a reminder that is still pending or awaiting its time and
        is not being delivered right now (claimed with an unexpired lease)."""
        now = ensure_utc(now)
        not_in_flight = or_(
            col(Reminder.last_error).is_(None),
            col(Reminder.last_error) != DELIVERY_IN_FLIGHT,
            col(Reminder.next_attempt_at).is_(None),
            col(Reminder.next_attempt_at) <= now,
        )
        result = self.session.execute(
            update(Reminder)
            .where(
                col(Reminder.id) == reminder_id,
                col(Reminder.user_id) == self.user_id,
                col(Reminder.status).in_([ReminderStatus.PENDING, ReminderStatus.AWAITING_TIME]),
                not_in_flight,
            )
            .values(status=ReminderStatus.CANCELLED)
        )
        self._commit()
        if result.rowcount == 1:
            return CancelOutcome.CANCELLED
        reminder = self.get_reminder(reminder_id)
        if (
            reminder is not None
            and reminder.status == ReminderStatus.PENDING
            and reminder.last_error == DELIVERY_IN_FLIGHT
            and reminder.next_attempt_at is not None
            and reminder.next_attempt_at > now
        ):
            return CancelOutcome.IN_FLIGHT
        return CancelOutcome.GONE

    # Delivery state machine (D7). Every transition is a conditional UPDATE on the
    # attempt counter the caller saw, so two overlapping dispatch runs can never both
    # claim, or both finish, the same delivery attempt.
    def due_reminders(self, now: datetime) -> list[Reminder]:
        """PENDING reminders whose notice time has come and that are not backing off."""
        now = ensure_utc(now)
        stmt = (
            select(Reminder)
            .where(
                Reminder.user_id == self.user_id,
                Reminder.status == ReminderStatus.PENDING,
                col(Reminder.notify_at) <= now,
                or_(col(Reminder.next_attempt_at).is_(None), col(Reminder.next_attempt_at) <= now),
            )
            .order_by(col(Reminder.notify_at), col(Reminder.created_at))
        )
        return list(self.session.exec(stmt).all())

    def _transition(self, reminder_id: str, expected_attempts: int, values: dict) -> bool:
        result = self.session.execute(
            update(Reminder)
            .where(
                col(Reminder.id) == reminder_id,
                col(Reminder.user_id) == self.user_id,
                col(Reminder.status) == ReminderStatus.PENDING,
                col(Reminder.attempts) == expected_attempts,
            )
            .values(**values)
        )
        self._commit()
        return result.rowcount == 1

    def claim_reminder(self, reminder_id: str, *, attempts: int, lease_until: datetime) -> bool:
        """Start delivery attempt `attempts + 1`; the lease keeps other runs (and
        `/cancelar`) away until it expires."""
        values = {
            "attempts": attempts + 1,
            "next_attempt_at": ensure_utc(lease_until),
            "last_error": DELIVERY_IN_FLIGHT,
        }
        return self._transition(reminder_id, attempts, values)

    def mark_reminder_sent(self, reminder_id: str, *, attempts: int, sent_at: datetime) -> bool:
        values = {
            "status": ReminderStatus.SENT,
            "sent_at": ensure_utc(sent_at),
            "next_attempt_at": None,
            "last_error": None,
        }
        return self._transition(reminder_id, attempts, values)

    def mark_reminder_failed(
        self,
        reminder_id: str,
        *,
        attempts: int,
        error: str,
        retry_at: datetime | None,
    ) -> bool:
        """Record a failed attempt: retry at `retry_at`, or FAILED for good when None."""
        values = {
            "status": ReminderStatus.PENDING if retry_at else ReminderStatus.FAILED,
            "next_attempt_at": ensure_utc(retry_at) if retry_at else None,
            "last_error": error,
        }
        return self._transition(reminder_id, attempts, values)

    # ------------------------------------------------------------ weekly digest
    def has_digest(self, period_key: str) -> bool:
        stmt = select(DigestRun.id).where(
            DigestRun.user_id == self.user_id, DigestRun.period_key == period_key
        )
        return self.session.exec(stmt).first() is not None

    def record_digest(self, period_key: str, *, sent_at: datetime) -> bool:
        """Record a delivered digest; False when the period was already recorded."""
        self.session.add(
            DigestRun(user_id=self.user_id, period_key=period_key, sent_at=ensure_utc(sent_at))
        )
        try:
            self._commit()
        except IntegrityError:
            self.session.rollback()
            return False
        return True

    def save_reminder(self, reminder: Reminder) -> Reminder:
        if reminder.user_id != self.user_id:
            raise NotFoundError("reminder")
        return self._save(reminder)

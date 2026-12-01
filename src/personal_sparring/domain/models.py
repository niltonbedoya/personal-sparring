"""SQLModel tables and domain enums.

All datetimes are timezone-aware UTC; see
`personal_sparring.domain.clock`.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import StrEnum

from sqlalchemy import JSON, Column, UniqueConstraint
from sqlmodel import Field, SQLModel

from personal_sparring.domain.clock import utcnow


def new_id() -> str:
    return uuid.uuid4().hex


class ConversationState(StrEnum):
    ONBOARDING = "onboarding"
    ACTIVE = "activo"
    AWAITING_CHRONICLE = "esperando_confirmacion_bitacora"


class FrontWeight(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    RELEASED = "released"
    UNKNOWN = "unknown"


class ChronicleCategory(StrEnum):
    KEY_DECISIONS = "decisiones_clave"
    PEOPLE_DYNAMICS = "personas_dinamicas"


class ProposalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    DISCARDED = "discarded"


class ReminderStatus(StrEnum):
    AWAITING_TIME = "awaiting_time"
    PENDING = "pending"
    SENT = "sent"
    FAILED = "failed"
    CANCELLED = "cancelled"


class User(SQLModel, table=True):
    __tablename__ = "users"

    id: str = Field(default_factory=new_id, primary_key=True)
    telegram_chat_id: int = Field(unique=True, index=True)
    display_name: str = ""
    state: ConversationState = ConversationState.ONBOARDING
    timezone: str = "Europe/Madrid"
    onboarding_step: int = 0
    created_at: datetime = Field(default_factory=utcnow)


class UserProfile(SQLModel, table=True):
    __tablename__ = "user_profiles"

    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(foreign_key="users.id", unique=True, index=True)
    role_context: str = ""
    professional_biases: list[str] = Field(default_factory=list, sa_column=Column(JSON))
    life_priorities: str = ""
    relational_dynamics: str = ""
    cognitive_style: str = ""
    notes: str = ""
    updated_at: datetime = Field(default_factory=utcnow)


class ActiveFront(SQLModel, table=True):
    __tablename__ = "active_fronts"
    __table_args__ = (UniqueConstraint("user_id", "name_key"),)

    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(foreign_key="users.id", index=True)
    name: str
    name_key: str = Field(index=True)
    status: str = ""
    weight: FrontWeight = FrontWeight.UNKNOWN
    next_milestone: str = ""
    notes: str = ""
    updated_at: datetime = Field(default_factory=utcnow)


class ChronicleProposal(SQLModel, table=True):
    __tablename__ = "chronicle_proposals"

    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(foreign_key="users.id", index=True)
    category: ChronicleCategory
    period: str = ""
    title: str
    summary: str
    learning: str = ""
    criterion: str = ""
    person: str | None = None
    status: ProposalStatus = ProposalStatus.PENDING
    created_at: datetime = Field(default_factory=utcnow)
    resolved_at: datetime | None = None


class ChronicleEntry(SQLModel, table=True):
    __tablename__ = "chronicle_entries"

    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(foreign_key="users.id", index=True)
    category: ChronicleCategory
    period: str = ""
    title: str
    summary: str
    learning: str = ""
    criterion: str = ""
    person: str | None = None
    source: str = "conversation"
    proposal_id: str | None = Field(default=None, unique=True)
    created_at: datetime = Field(default_factory=utcnow)


class Reminder(SQLModel, table=True):
    __tablename__ = "reminders"

    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(foreign_key="users.id", index=True)
    task: str
    due_at: datetime | None = None
    notify_at: datetime | None = Field(default=None, index=True)
    status: ReminderStatus = Field(default=ReminderStatus.PENDING, index=True)
    attempts: int = 0
    next_attempt_at: datetime | None = None
    last_error: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    sent_at: datetime | None = None


class DigestRun(SQLModel, table=True):
    """A weekly digest delivered to a user (D8): one row per user and ISO week, written
    only after successful delivery, so a week is never sent twice."""

    __tablename__ = "digest_runs"
    __table_args__ = (UniqueConstraint("user_id", "period_key"),)

    id: int | None = Field(default=None, primary_key=True)
    user_id: str = Field(foreign_key="users.id", index=True)
    period_key: str  # ISO week in the user's timezone, e.g. "2026-W53"
    sent_at: datetime = Field(default_factory=utcnow)


class MemoryDomain(StrEnum):
    """Work and personal memory are stored apart and never loaded together (S18)."""

    WORK = "laboral"
    PERSONAL = "personal"


class MemoryKind(StrEnum):
    TOPIC = "tema"
    DECISION = "decision"
    PENDING = "pendiente"


class MemoryStatus(StrEnum):
    OPEN = "abierto"  # pending items only
    DONE = "hecho"  # pending items only
    NONE = "-"  # topics and decisions have no status


class MemoryItem(SQLModel, table=True):
    """Working memory distilled from the conversation every few messages (S18).

    One row per topic, decision or pending item, always in exactly one domain. A link to
    an item of the other domain (`related_id`) records that they are related without
    mixing them: each domain's context only shows the related item's title.
    """

    __tablename__ = "memory_items"

    id: str = Field(default_factory=new_id, primary_key=True)
    user_id: str = Field(foreign_key="users.id", index=True)
    domain: MemoryDomain = Field(index=True)
    kind: MemoryKind = Field(index=True)
    title: str
    detail: str = ""
    status: MemoryStatus = MemoryStatus.NONE
    # Soft references (no FK): a front replaced by a profile import or a forgotten item
    # only leaves a dangling id, which readers treat as "no link".
    front_id: str | None = None  # work only
    person: str | None = None  # personal only: name or role of the person involved
    related_id: str | None = None  # an item of the other domain
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class MemoryCursor(SQLModel, table=True):
    """Last conversation log already distilled into memory, per user."""

    __tablename__ = "memory_cursors"

    user_id: str = Field(foreign_key="users.id", primary_key=True)
    last_log_id: int = 0
    updated_at: datetime = Field(default_factory=utcnow)


class ConversationLog(SQLModel, table=True):
    __tablename__ = "conversation_logs"

    id: int | None = Field(default=None, primary_key=True)
    user_id: str = Field(foreign_key="users.id", index=True)
    role: str
    content: str
    node: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class InboundEvent(SQLModel, table=True):
    """Processed Telegram update ids (idempotency for webhook retries)."""

    __tablename__ = "inbound_events"

    update_id: int = Field(primary_key=True)
    chat_id: int = Field(index=True)
    kind: str = "message"
    received_at: datetime = Field(default_factory=utcnow)

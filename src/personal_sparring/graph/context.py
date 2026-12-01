"""Minimal context per case (D2).

Each builder reads only through a `TenantRepository` (always `user_id`-scoped) and keeps
an explicit whitelist of fields: nothing outside it ever reaches the LLM provider.
User-authored text (history turns and the current message) is fenced as untrusted data;
profile data travels as JSON in a separate fenced `<user_context>` block.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from personal_sparring.domain.clock import utcnow
from personal_sparring.domain.models import (
    ActiveFront,
    ChronicleCategory,
    ChronicleEntry,
    FrontWeight,
    MemoryDomain,
    MemoryItem,
    MemoryKind,
    MemoryStatus,
)
from personal_sparring.graph.prompts import (
    fence_user_context,
    fence_user_input,
    neutralize_tags,
)
from personal_sparring.graph.replies import TOPIC_CLOSED_SUGGESTION, TOPIC_SUGGESTION_SEPARATOR
from personal_sparring.llm.base import Message
from personal_sparring.persistence.repositories import TenantRepository

HISTORY_TURNS = 8
# The end-of-topic summary looks further back: it condenses the whole conversation.
SUMMARY_HISTORY_TURNS = 16
MEMORIA_TURNS = 12
TURN_MAX_CHARS = 500
KEY_DECISIONS_LIMIT = 3
PEOPLE_DYNAMICS_LIMIT = 5
COGNITIVE_STYLE_MAX_CHARS = 1500
RELATIONAL_DYNAMICS_MAX_CHARS = 2500
LIFE_PRIORITIES_MAX_CHARS = 2000
FRONTS_LIMIT = 15
FRONT_FIELD_MAX_CHARS = 200
BIASES_LIMIT = 10
BIAS_MAX_CHARS = 200
CHRONICLE_FIELD_MAX_CHARS = 300
MEMORY_PENDING_LIMIT = 8
MEMORY_DECISIONS_LIMIT = 5
MEMORY_TOPICS_LIMIT = 5
MEMORY_DETAIL_MAX_CHARS = 200
# Heaviest fronts first when the cap applies; released fronts matter least.
_FRONT_PRIORITY = [
    FrontWeight.HIGH,
    FrontWeight.MEDIUM,
    FrontWeight.LOW,
    FrontWeight.UNKNOWN,
    FrontWeight.RELEASED,
]
# Nodes whose replies are LLM conversation (see `TurnOutput.log_node`).
LLM_REPLY_NODES = frozenset({"laboral", "personal"})


@dataclass(frozen=True)
class Turn:
    role: str  # "user" | "assistant"
    content: str


@dataclass(frozen=True)
class CaseContext:
    case: str
    data: dict[str, Any]
    history: tuple[Turn, ...] = ()

    def render_data(self) -> str:
        return json.dumps(self.data, ensure_ascii=False, indent=1)

    def to_messages(self, system_prompt: str, current_text: str) -> list[Message]:
        messages = [
            Message("system", system_prompt),
            Message("user", fence_user_context(self.render_data())),
        ]
        for turn in self.history:
            if turn.role == "user":
                messages.append(Message("user", fence_user_input(turn.content)))
            else:
                messages.append(Message("assistant", neutralize_tags(turn.content)))
        messages.append(Message("user", fence_user_input(current_text)))
        return messages


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1] + "…"


_TOPIC_SUFFIX = f"{TOPIC_SUGGESTION_SEPARATOR}{TOPIC_CLOSED_SUGGESTION}"


def without_topic_suggestion(text: str) -> str:
    """Drop the deterministic `/bitacora` suggestion appended after the audit (D6)."""
    return text.removesuffix(_TOPIC_SUFFIX)


def recent_history(repo: TenantRepository, *, turns: int, current_text: str) -> tuple[Turn, ...]:
    """Last `turns` conversational messages, each truncated to `TURN_MAX_CHARS`.

    Only free user text and LLM replies count: commands and deterministic replies (profile
    and fronts dumps, help, placeholders) are skipped, otherwise they would smuggle fields
    outside the case whitelist into the prompt. The current message (already logged by
    the service before the graph runs) is excluded.
    """
    logs = repo.recent_conversation(turns + 1, assistant_nodes=LLM_REPLY_NODES)
    if logs and current_text and logs[-1].role == "user" and logs[-1].content == current_text:
        logs = logs[:-1]
    return tuple(
        Turn(role=log.role, content=truncate(_replayable(log), TURN_MAX_CHARS))
        for log in logs[max(0, len(logs) - turns) :]
    )


def _replayable(log) -> str:
    return without_topic_suggestion(log.content) if log.role == "assistant" else log.content


def last_llm_node(repo: TenantRepository) -> str | None:
    """Node ("laboral" or "personal") of the latest LLM conversation reply, if any."""
    logs = repo.recent_conversation(MEMORIA_TURNS, assistant_nodes=LLM_REPLY_NODES)
    for log in reversed(logs):
        if log.role == "assistant":
            return log.node
    return None


def top_fronts(repo: TenantRepository) -> list[ActiveFront]:
    """At most `FRONTS_LIMIT` fronts, heaviest first (then by name)."""
    fronts = sorted(repo.list_fronts(), key=lambda f: (_FRONT_PRIORITY.index(f.weight), f.name_key))
    return fronts[:FRONTS_LIMIT]


def _entry(entry: ChronicleEntry, *, with_person: bool) -> dict[str, Any]:
    data = {
        "period": entry.period,
        "title": entry.title,
        "summary": truncate(entry.summary, CHRONICLE_FIELD_MAX_CHARS),
        "learning": truncate(entry.learning, CHRONICLE_FIELD_MAX_CHARS),
        "criterion": truncate(entry.criterion, CHRONICLE_FIELD_MAX_CHARS),
    }
    if with_person:
        data["person"] = entry.person or ""
    return data


def days_since(value: datetime, now: datetime) -> int:
    """Whole days between `value` and `now` (a naive value is read as UTC)."""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return max(0, (now - value).days)


def memory_block(repo: TenantRepository, domain: MemoryDomain) -> dict[str, Any]:
    """S18: this domain's open pending items and latest decisions and topics.

    Only items of `domain` are read; a link to the other domain shows its title alone.
    Empty when there is nothing stored (the key is then left out of the context).
    """
    pending = repo.list_memory(
        domain=domain,
        kinds=[MemoryKind.PENDING],
        status=MemoryStatus.OPEN,
        limit=MEMORY_PENDING_LIMIT,
    )
    decisions = repo.list_memory(
        domain=domain, kinds=[MemoryKind.DECISION], limit=MEMORY_DECISIONS_LIMIT
    )
    topics = repo.list_memory(domain=domain, kinds=[MemoryKind.TOPIC], limit=MEMORY_TOPICS_LIMIT)
    if not (pending or decisions or topics):
        return {}
    fronts = {front.id: front.name for front in repo.list_fronts()}

    def entry(item: MemoryItem) -> dict[str, Any]:
        data: dict[str, Any] = {
            "title": item.title,
            "detail": truncate(item.detail, MEMORY_DETAIL_MAX_CHARS),
            "date": item.updated_at.date().isoformat(),
        }
        if item.front_id and item.front_id in fronts:
            data["front"] = fronts[item.front_id]
        if item.person:
            data["person"] = item.person
        related = repo.get_memory_item(item.related_id) if item.related_id else None
        if related is not None and related.domain != domain:
            data["related"] = related.title
        return data

    return {
        "pending": [entry(item) for item in pending],
        "decisions": [entry(item) for item in decisions],
        "topics": [entry(item) for item in topics],
    }


def _memory(repo: TenantRepository, domain: MemoryDomain) -> dict[str, Any]:
    block = memory_block(repo, domain)
    return {"memory": block} if block else {}


def build_laboral_context(
    repo: TenantRepository,
    *,
    current_text: str,
    history_turns: int = HISTORY_TURNS,
    now: datetime | None = None,
) -> CaseContext:
    profile = repo.get_profile()
    now = now or utcnow()
    fronts = [
        {
            "name": front.name,
            "weight": front.weight.value,
            "status": truncate(front.status, FRONT_FIELD_MAX_CHARS),
            "next_milestone": truncate(front.next_milestone, FRONT_FIELD_MAX_CHARS),
            # Lets the specialist ask about a front whose status may be stale.
            "days_since_update": days_since(front.updated_at, now),
        }
        for front in top_fronts(repo)
    ]
    decisions = repo.recent_chronicle(ChronicleCategory.KEY_DECISIONS, KEY_DECISIONS_LIMIT)
    return CaseContext(
        case="laboral",
        data={
            "fronts": fronts,
            "professional_biases": [
                truncate(bias, BIAS_MAX_CHARS)
                for bias in (profile.professional_biases if profile else [])[:BIASES_LIMIT]
            ],
            "decisions": [_entry(e, with_person=False) for e in decisions],
            **_memory(repo, MemoryDomain.WORK),
        },
        history=recent_history(repo, turns=history_turns, current_text=current_text),
    )


def build_personal_context(
    repo: TenantRepository, *, current_text: str, history_turns: int = HISTORY_TURNS
) -> CaseContext:
    profile = repo.get_profile()
    people = repo.recent_chronicle(ChronicleCategory.PEOPLE_DYNAMICS, PEOPLE_DYNAMICS_LIMIT)
    return CaseContext(
        case="personal",
        data={
            "cognitive_style": truncate(
                profile.cognitive_style if profile else "", COGNITIVE_STYLE_MAX_CHARS
            ),
            "relational_dynamics": truncate(
                profile.relational_dynamics if profile else "", RELATIONAL_DYNAMICS_MAX_CHARS
            ),
            "life_priorities": truncate(
                profile.life_priorities if profile else "", LIFE_PRIORITIES_MAX_CHARS
            ),
            "people_dynamics": [_entry(e, with_person=True) for e in people],
            **_memory(repo, MemoryDomain.PERSONAL),
        },
        history=recent_history(repo, turns=history_turns, current_text=current_text),
    )


def build_memoria_context(repo: TenantRepository, *, current_text: str) -> CaseContext:
    return CaseContext(
        case="memoria",
        data={"front_names": [front.name for front in top_fronts(repo)]},
        history=recent_history(repo, turns=MEMORIA_TURNS, current_text=current_text),
    )


def build_reminder_context(repo: TenantRepository, *, now: datetime | None = None) -> CaseContext:
    timezone = repo.get_user().timezone
    local_now = (now or utcnow()).astimezone(ZoneInfo(timezone))
    return CaseContext(
        case="reminder",
        data={"timezone": timezone, "local_now": local_now.isoformat(timespec="seconds")},
    )

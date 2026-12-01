"""Structured working memory (S18).

After a turn has been answered, every `MEMORY_EVERY_MESSAGES` new conversational messages
are distilled by the LLM into topics, decisions and pending items, stored as rows of
`memory_items`. Work and personal memory never mix:

- each message belongs to the domain of the node that answered it (`laboral` -> work,
  `personal` -> personal), and each domain is distilled in its own LLM call that only
  sees that domain's messages and memory;
- the other domain contributes item titles only, so a related item can be linked
  (`related_id`) without copying its content.

Everything the LLM returns is validated deterministically (caps, fence tags, prompt
leakage, known fronts, known titles). Provider failures keep the messages for the next
run; unusable output skips them so a broken batch is never paid for twice. Nothing is
ever logged except counts and hashed ids.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from sqlmodel import Session

from personal_sparring.domain.clock import utcnow
from personal_sparring.domain.models import (
    ConversationLog,
    MemoryDomain,
    MemoryItem,
    MemoryKind,
    MemoryStatus,
)
from personal_sparring.graph.audit import has_leakage
from personal_sparring.graph.context import LLM_REPLY_NODES, truncate, without_topic_suggestion
from personal_sparring.graph.prompts import (
    MEMORY_EXTRACTION_SYSTEM_PROMPT,
    fence_user_context,
    fence_user_input,
    neutralize_tags,
)
from personal_sparring.graph.replies import fold_title
from personal_sparring.graph.routing import structured_or_none
from personal_sparring.graph.schemas import ExtractedMemoryItem, MemoryExtraction
from personal_sparring.llm.base import LLMClient, LLMError, LLMUnavailableError, Message
from personal_sparring.observability.logging import hash_user_id, log_event
from personal_sparring.persistence.repositories import TenantRepository

logger = logging.getLogger("personal_sparring.memory")

BATCH_MAX_MESSAGES = 24
TURN_MAX_CHARS = 800
ITEMS_PER_BATCH = 8
TITLE_MAX_CHARS = 120
DETAIL_MAX_CHARS = 500
PERSON_MAX_CHARS = 80
OPEN_PENDING_LIMIT = 20
RECENT_TITLES_LIMIT = 15
OTHER_TITLES_LIMIT = 10
FRONT_NAMES_LIMIT = 15

_NODE_DOMAINS = {"laboral": MemoryDomain.WORK, "personal": MemoryDomain.PERSONAL}


@dataclass
class ConsolidationResult:
    processed: int = 0  # conversational messages consumed (cursor advance)
    added: dict[str, int] = field(default_factory=dict)
    completed: int = 0
    outcome: str = "skipped"


def _clean(text: str | None, limit: int) -> str:
    return truncate(" ".join(neutralize_tags(text or "").split()), limit)


def split_by_domain(
    logs: list[ConversationLog],
) -> tuple[dict[MemoryDomain, list[ConversationLog]], int]:
    """Assign each message to the domain of the reply that answered it.

    Returns the messages per domain and the id of the last log consumed. Trailing user
    messages that have no reply yet are left for the next run.
    """
    domains: dict[MemoryDomain, list[ConversationLog]] = {}
    waiting: list[ConversationLog] = []
    last_id = 0
    for log in logs:
        if log.role == "user":
            waiting.append(log)
            continue
        domain = _NODE_DOMAINS.get(log.node or "")
        if domain is None:
            waiting = []
            last_id = log.id or last_id
            continue
        domains.setdefault(domain, []).extend([*waiting, log])
        waiting = []
        last_id = log.id or last_id
    return domains, last_id


class MemoryConsolidator:
    def __init__(
        self,
        *,
        llm: LLMClient,
        session_factory: Callable[[], Session],
        every_messages: int,
    ) -> None:
        self.llm = llm
        self.session_factory = session_factory
        self.every = every_messages

    # ------------------------------------------------------------------ entry point
    def maybe_consolidate(self, user_id: str) -> ConsolidationResult:
        """Distill pending messages when enough have accumulated. Never raises."""
        result = ConsolidationResult()
        if self.every <= 0:
            return result
        try:
            result = self._run(user_id)
        except LLMUnavailableError:
            return result  # no model configured: nothing to distill, nothing to report
        except LLMError:
            result.outcome = "provider_error"  # messages stay pending for the next run
        except Exception as exc:  # noqa: BLE001 - memory must never break a turn
            result.outcome = f"error:{type(exc).__name__}"
        if result.outcome != "skipped":
            log_event(
                logger,
                "memory.consolidated",
                level=logging.INFO if result.outcome == "ok" else logging.WARNING,
                user=hash_user_id(user_id),
                outcome=result.outcome,
                processed=result.processed,
                added=result.added,
                completed=result.completed,
            )
        return result

    def _run(self, user_id: str) -> ConsolidationResult:
        result = ConsolidationResult()
        with self.session_factory() as session:
            repo = TenantRepository(session, user_id)
            cursor = repo.memory_cursor()
            logs = repo.conversation_after(
                cursor, BATCH_MAX_MESSAGES, assistant_nodes=LLM_REPLY_NODES
            )
        if len(logs) < self.every:
            return result
        by_domain, last_id = split_by_domain(logs)
        if not last_id:
            return result
        usable = True
        for domain, domain_logs in by_domain.items():
            answer = self._extract(user_id, domain, domain_logs)
            if answer is None:
                usable = False
                continue
            added, completed = self._store(user_id, domain, answer)
            for kind, count in added.items():
                result.added[kind] = result.added.get(kind, 0) + count
            result.completed += completed
        with self.session_factory() as session:
            TenantRepository(session, user_id).set_memory_cursor(last_id)
        result.processed = sum(1 for log in logs if (log.id or 0) <= last_id)
        result.outcome = "ok" if usable else "invalid_output"
        return result

    # --------------------------------------------------------------------- the LLM
    def _context(self, repo: TenantRepository, domain: MemoryDomain) -> dict:
        other = MemoryDomain.PERSONAL if domain == MemoryDomain.WORK else MemoryDomain.WORK
        open_pending = repo.list_memory(
            domain=domain,
            kinds=[MemoryKind.PENDING],
            status=MemoryStatus.OPEN,
            limit=OPEN_PENDING_LIMIT,
        )
        recent = repo.list_memory(
            domain=domain,
            kinds=[MemoryKind.TOPIC, MemoryKind.DECISION],
            limit=RECENT_TITLES_LIMIT,
        )
        data: dict = {
            "domain": domain.value,
            "open_pending": [item.title for item in open_pending],
            "recent_titles": [item.title for item in recent],
            "other_domain_titles": [
                item.title for item in repo.list_memory(domain=other, limit=OTHER_TITLES_LIMIT)
            ],
        }
        if domain == MemoryDomain.WORK:
            data["fronts"] = [front.name for front in repo.list_fronts()][:FRONT_NAMES_LIMIT]
        return data

    def _extract(
        self, user_id: str, domain: MemoryDomain, logs: list[ConversationLog]
    ) -> MemoryExtraction | None:
        with self.session_factory() as session:
            data = self._context(TenantRepository(session, user_id), domain)
        messages = [
            Message("system", MEMORY_EXTRACTION_SYSTEM_PROMPT),
            Message("user", fence_user_context(json.dumps(data, ensure_ascii=False, indent=1))),
        ]
        for log in logs:
            if log.role == "user":
                messages.append(
                    Message("user", fence_user_input(truncate(log.content, TURN_MAX_CHARS)))
                )
            else:
                reply = truncate(without_topic_suggestion(log.content), TURN_MAX_CHARS)
                messages.append(Message("assistant", neutralize_tags(reply)))
        # Provider failures propagate (the batch stays pending); bad output -> None.
        return structured_or_none(self.llm, messages, MemoryExtraction, purpose="memory")

    # ------------------------------------------------------------------- storage
    def _store(
        self, user_id: str, domain: MemoryDomain, answer: MemoryExtraction
    ) -> tuple[dict[str, int], int]:
        added: dict[str, int] = {}
        with self.session_factory() as session:
            repo = TenantRepository(session, user_id, autocommit=False)
            other = MemoryDomain.PERSONAL if domain == MemoryDomain.WORK else MemoryDomain.WORK
            others = {fold_title(i.title): i for i in repo.list_memory(domain=other)}
            mine = repo.list_memory(domain=domain)

            completed = 0
            open_pending = {
                fold_title(i.title): i
                for i in mine
                if i.kind == MemoryKind.PENDING and i.status == MemoryStatus.OPEN
            }
            for title in answer.completed[:ITEMS_PER_BATCH]:
                item = open_pending.pop(fold_title(title), None)
                if item is not None and repo.complete_pending(item.id) is not None:
                    completed += 1

            existing = {(i.kind, fold_title(i.title)): i for i in mine}
            for extracted in answer.items[:ITEMS_PER_BATCH]:
                stored = self._store_item(repo, domain, extracted, existing, others)
                if stored is not None:
                    added[stored.kind.value] = added.get(stored.kind.value, 0) + 1
                    existing[(stored.kind, fold_title(stored.title))] = stored
            session.commit()
        return added, completed

    def _store_item(
        self,
        repo: TenantRepository,
        domain: MemoryDomain,
        extracted: ExtractedMemoryItem,
        existing: dict[tuple[MemoryKind, str], MemoryItem],
        others: dict[str, MemoryItem],
    ) -> MemoryItem | None:
        title = _clean(extracted.title, TITLE_MAX_CHARS)
        detail = _clean(extracted.detail, DETAIL_MAX_CHARS)
        if not title or has_leakage(f"{title}\n{detail}"):
            return None
        kind = MemoryKind(extracted.kind)
        related = others.get(fold_title(extracted.related_to or ""))
        current = existing.get((kind, fold_title(title)))
        # Same title again: refresh it instead of storing a duplicate. A pending item that
        # was already done is a new one (it came back).
        came_back = current is not None and (
            kind == MemoryKind.PENDING and current.status == MemoryStatus.DONE
        )
        if current is not None and not came_back:
            if detail:
                current.detail = detail
            if related is not None and current.related_id is None:
                current.related_id = related.id
            current.updated_at = utcnow()
            repo.session.add(current)
            repo.session.flush()
            return None
        front_id = None
        if domain == MemoryDomain.WORK and extracted.front:
            front = repo.find_front(extracted.front)
            front_id = front.id if front is not None else None
        person = _clean(extracted.person, PERSON_MAX_CHARS) or None
        item = repo.add_memory_item(
            domain=domain,
            kind=kind,
            title=title,
            detail=detail,
            front_id=front_id,
            person=person if domain == MemoryDomain.PERSONAL else None,
            related_id=related.id if related is not None else None,
        )
        if related is not None and related.related_id is None:
            related.related_id = item.id  # the link is visible from both sides
            repo.session.add(related)
            repo.session.flush()
        return item

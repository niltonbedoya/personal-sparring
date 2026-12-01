"""Deterministic memory commands (S18): `/memoria`, `/pendientes`, `/hecho`, `/olvidar`.

No LLM call. Codes are the first characters of the item id (stable, like reminders);
every lookup goes through the tenant-scoped repository, so another user's code is
simply "not found".
"""

from __future__ import annotations

import re

from personal_sparring.domain.models import MemoryKind, MemoryStatus
from personal_sparring.graph import replies
from personal_sparring.persistence.repositories import TenantRepository

CODE_PATTERN = re.compile(r"[0-9a-f]{4,32}")
FORGET_ALL_WORDS = frozenset({"todo", "toda", "all"})
LIST_LIMIT = 200


def _argument(text: str) -> str:
    parts = text.split(maxsplit=1)
    return parts[1].strip().casefold() if len(parts) > 1 else ""


def list_memory(repo: TenantRepository, *, pending_only: bool = False) -> str:
    return replies.memory_list_reply(
        repo.list_memory(limit=LIST_LIMIT), repo.list_fronts(), pending_only=pending_only
    )


def _find_one(repo: TenantRepository, code: str):
    if not CODE_PATTERN.fullmatch(code):
        return None, None
    matches = repo.find_memory_items(code)
    if len(matches) > 1:
        return None, replies.MEMORY_AMBIGUOUS_REPLY
    if not matches:
        return None, replies.MEMORY_NOT_FOUND_REPLY
    return matches[0], None


def mark_done(repo: TenantRepository, text: str) -> str:
    code = _argument(text)
    if not CODE_PATTERN.fullmatch(code):
        return replies.PENDING_DONE_USAGE_REPLY
    item, error = _find_one(repo, code)
    if item is None:
        return error or replies.PENDING_DONE_USAGE_REPLY
    if item.kind != MemoryKind.PENDING or item.status != MemoryStatus.OPEN:
        return replies.PENDING_NOT_OPEN_REPLY
    repo.complete_pending(item.id)
    return replies.PENDING_DONE_REPLY.format(title=item.title)


def forget(repo: TenantRepository, text: str) -> str:
    argument = _argument(text)
    if argument in FORGET_ALL_WORDS:
        return replies.MEMORY_ALL_FORGOTTEN_REPLY.format(count=repo.delete_memory())
    if not CODE_PATTERN.fullmatch(argument):
        return replies.MEMORY_FORGET_USAGE_REPLY
    item, error = _find_one(repo, argument)
    if item is None:
        return error or replies.MEMORY_FORGET_USAGE_REPLY
    title = item.title
    repo.delete_memory_item(item.id)
    return replies.MEMORY_FORGOTTEN_REPLY.format(title=title)

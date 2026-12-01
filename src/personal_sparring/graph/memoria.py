"""Memory node logic (D6, S8): chronicle proposals, explicit approval and front changes.

Inviolable (S8, CLAUDE.md §6.4): nothing is written to `chronicle_entries` here except
through `TenantRepository.approve_proposal`, and only after the user's explicit approval
(the `Guardar` button or a yes-word while `esperando_confirmacion_bitacora`). The LLM
only drafts proposals; every reply of this module is deterministic, so it is logged as
`memoria/static` and never replayed as conversation history.

LLM calls get the D2 memoria context only (front names + last 12 conversational turns,
fenced). Free-text `memoria` messages may change active fronts only: profile fields such
as the cognitive style feed the Case B prompts, so a misclassified sentence must never
rewrite them (they come from onboarding or the explicit Markdown import).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from personal_sparring.domain.clock import utcnow
from personal_sparring.domain.models import (
    ActiveFront,
    ChronicleCategory,
    ChronicleProposal,
    ConversationState,
    FrontWeight,
    ProposalStatus,
)
from personal_sparring.graph import audit, replies
from personal_sparring.graph.context import (
    FRONT_FIELD_MAX_CHARS,
    CaseContext,
    build_memoria_context,
    truncate,
)
from personal_sparring.graph.prompts import (
    CHRONICLE_DRAFT_SYSTEM_PROMPT,
    FRONT_CHANGES_SYSTEM_PROMPT,
    neutralize_tags,
)
from personal_sparring.graph.routing import structured_or_none
from personal_sparring.graph.schemas import ChronicleDraft, FrontChange, ProfileUpdate
from personal_sparring.llm.base import LLMClient, LLMError, LLMUnavailableError
from personal_sparring.persistence.repositories import TenantRepository

# `chronicle:<verb>:<proposal id>`; ids are uuid4 hex (32 chars) -> at most 50 bytes.
CALLBACK_PATTERN = re.compile(r"chronicle:(save|discard):([0-9a-f]{32})")
SAVE, DISCARD = "save", "discard"

TITLE_MAX_CHARS = 120
PERSON_MAX_CHARS = 120
ENTRY_FIELD_MAX_CHARS = 1000
FRONT_NAME_MAX_CHARS = 80
MAX_FRONT_CHANGES = 10

Buttons = list[dict[str, str]]


@dataclass(frozen=True)
class MemoriaReply:
    reply: str
    buttons: Buttons


def callback_data(verb: str, proposal_id: str) -> str:
    return f"chronicle:{verb}:{proposal_id}"


def proposal_buttons(proposal_id: str) -> Buttons:
    return [
        {"text": replies.CHRONICLE_SAVE_BUTTON, "callback_data": callback_data(SAVE, proposal_id)},
        {
            "text": replies.CHRONICLE_DISCARD_BUTTON,
            "callback_data": callback_data(DISCARD, proposal_id),
        },
    ]


# ----------------------------------------------------------------- /bitacora (draft)
def memoria_context(session_factory, user_id: str, text: str) -> CaseContext:
    with session_factory() as session:
        return build_memoria_context(TenantRepository(session, user_id), current_text=text)


def draft(llm: LLMClient, context: CaseContext, text: str) -> ChronicleDraft | None:
    """The draft, or None when the model answered badly or the provider failed (one call
    then: no repair is attempted against a provider that is down)."""
    messages = context.to_messages(CHRONICLE_DRAFT_SYSTEM_PROMPT, text)
    try:
        answer = structured_or_none(llm, messages, ChronicleDraft, purpose="memoria")
    except LLMUnavailableError:
        raise  # no provider configured: the runner answers with its notice
    except LLMError:
        return None
    return checked_draft(answer) if answer is not None else None


_DRAFT_TEXT_FIELDS = ("title", "summary", "learning", "criterion", "person")


def checked_draft(answer: ChronicleDraft) -> ChronicleDraft | None:
    """Deterministic gate for the (unaudited) draft, which may become stored content:
    fence tags are neutralized, and a draft that quotes the system prompts is refused."""
    cleaned = {
        name: neutralize_tags(value)
        for name in _DRAFT_TEXT_FIELDS
        if (value := getattr(answer, name)) is not None
    }
    if any(audit.has_leakage(value) for value in cleaned.values()):
        return None
    return answer.model_copy(update=cleaned)


def has_conversation(context: CaseContext) -> bool:
    return any(turn.role == "user" for turn in context.history)


def local_date(repo: TenantRepository) -> str:
    """Today in the user's timezone: the entry date is never taken from the LLM."""
    return utcnow().astimezone(ZoneInfo(repo.get_user().timezone)).date().isoformat()


def store_proposal(repo: TenantRepository, answer: ChronicleDraft) -> ChronicleProposal:
    """Supersede older pending proposals, store the new one and await confirmation.

    `repo` must not autocommit: the caller commits the three writes together. Keeping a
    single pending proposal means a yes-word can only approve the draft just shown.
    """
    for old in repo.pending_proposals():
        repo.discard_proposal(old.id)
    person = (answer.person or "").strip()
    proposal = repo.create_proposal(
        category=ChronicleCategory(answer.category),
        title=truncate(answer.title, TITLE_MAX_CHARS),
        summary=truncate(answer.summary, ENTRY_FIELD_MAX_CHARS),
        learning=truncate(answer.learning.strip(), ENTRY_FIELD_MAX_CHARS),
        criterion=truncate(answer.criterion.strip(), ENTRY_FIELD_MAX_CHARS),
        person=truncate(person, PERSON_MAX_CHARS) if person else None,
        period=local_date(repo),
    )
    repo.set_state(ConversationState.AWAITING_CHRONICLE)
    return proposal


def propose(session_factory, llm: LLMClient, user_id: str, text: str) -> MemoriaReply:
    context = memoria_context(session_factory, user_id, text)
    if not has_conversation(context):
        return MemoriaReply(replies.CHRONICLE_NOT_ENOUGH_REPLY, [])
    answer = draft(llm, context, text)
    if answer is None:
        return MemoriaReply(replies.CHRONICLE_DRAFT_FAILED_REPLY, [])
    with session_factory() as session:
        repo = TenantRepository(session, user_id, autocommit=False)
        proposal = store_proposal(repo, answer)
        session.commit()
        session.refresh(proposal)
        return MemoriaReply(
            replies.render_chronicle_proposal(proposal), proposal_buttons(proposal.id)
        )


# --------------------------------------------------------------- approve / discard
def _already(status: ProposalStatus) -> str:
    if status == ProposalStatus.APPROVED:
        return replies.CHRONICLE_ALREADY_SAVED_REPLY
    return replies.CHRONICLE_ALREADY_DISCARDED_REPLY


def resolve(repo: TenantRepository, proposal_id: str, verb: str) -> str:
    """Approve or discard one of the user's proposals (idempotent, tenant-scoped).

    `repo` must not autocommit. Unknown ids (including another user's: the repository
    filters by `user_id`) change nothing. A proposal that is no longer pending (a second
    tap, or a race lost against the conditional UPDATE) only gets a deterministic notice.
    """
    proposal = repo.get_proposal(proposal_id)
    if proposal is None:
        return replies.CHRONICLE_NOT_FOUND_REPLY
    if proposal.status != ProposalStatus.PENDING:
        return _already(proposal.status)
    try:
        if verb == SAVE:
            repo.approve_proposal(proposal_id)
        else:
            repo.discard_proposal(proposal_id)
    except ValueError:
        repo.session.rollback()
        current = repo.get_proposal(proposal_id)
        if current is None:
            return replies.CHRONICLE_NOT_FOUND_REPLY
        repo.session.refresh(current)
        return _already(current.status)
    repo.set_state(ConversationState.ACTIVE)
    repo.session.commit()
    return replies.CHRONICLE_SAVED_REPLY if verb == SAVE else replies.CHRONICLE_DISCARDED_REPLY


def resolve_callback(session_factory, user_id: str, data: str) -> MemoriaReply:
    match = CALLBACK_PATTERN.fullmatch(data or "")
    if match is None:
        return MemoriaReply(replies.CHRONICLE_NOT_FOUND_REPLY, [])
    verb, proposal_id = match.groups()
    with session_factory() as session:
        repo = TenantRepository(session, user_id, autocommit=False)
        return MemoriaReply(resolve(repo, proposal_id, verb), [])


def resolve_latest(session_factory, user_id: str, verb: str) -> MemoriaReply:
    """Text confirmation while awaiting: acts on the latest pending proposal."""
    with session_factory() as session:
        repo = TenantRepository(session, user_id, autocommit=False)
        pending = repo.pending_proposals()
        if not pending:
            repo.set_state(ConversationState.ACTIVE)
            session.commit()
            return MemoriaReply(replies.CHRONICLE_NO_PENDING_REPLY, [])
        latest = max(pending, key=lambda proposal: proposal.created_at)
        return MemoriaReply(resolve(repo, latest.id, verb), [])


# ----------------------------------------------------------- free-text front changes
def _field(value: str | None) -> str | None:
    text = " ".join((value or "").split())
    return truncate(text, FRONT_FIELD_MAX_CHARS) if text else None


def apply_change(repo: TenantRepository, change: FrontChange) -> tuple[str, ActiveFront] | None:
    """Apply one change through `upsert_front`; None when it changes nothing.

    `change` and `release` only touch fronts the user already has (tenant-scoped lookup);
    `add` of an existing front behaves like `change`. Lookup uses the full name (the
    length cap only applies to a new front), and an "unknown" weight only describes a
    new front: it never overwrites a recorded weight.
    """
    name = " ".join(change.name.split())
    existing = repo.find_front(name)
    status, milestone = _field(change.status), _field(change.next_milestone)
    weight = FrontWeight(change.weight) if change.weight else None
    if weight == FrontWeight.UNKNOWN:
        weight = None
    if change.action == "release" or weight == FrontWeight.RELEASED:
        if existing is None:
            return None
        front = repo.upsert_front(
            existing.name, weight=FrontWeight.RELEASED, status=status, next_milestone=milestone
        )
        return replies.FRONT_RELEASED, front
    if existing is None:
        if change.action != "add":
            return None
        front = repo.upsert_front(
            truncate(name, FRONT_NAME_MAX_CHARS),
            weight=weight or FrontWeight.UNKNOWN,
            status=status,
            next_milestone=milestone,
        )
        return replies.FRONT_ADDED, front
    if weight is None and status is None and milestone is None:
        return None
    front = repo.upsert_front(existing.name, weight=weight, status=status, next_milestone=milestone)
    return replies.FRONT_CHANGED, front


def change_fronts(session_factory, llm: LLMClient, user_id: str, text: str) -> MemoriaReply:
    context = memoria_context(session_factory, user_id, text)
    messages = context.to_messages(FRONT_CHANGES_SYSTEM_PROMPT, text)
    # Provider failures propagate (runner fallback, a single call), as in every node.
    answer = structured_or_none(llm, messages, ProfileUpdate, purpose="memoria")
    if answer is None or not answer.changes:
        return MemoriaReply(replies.NO_PROFILE_CHANGES_REPLY, [])
    with session_factory() as session:
        repo = TenantRepository(session, user_id, autocommit=False)
        applied = [
            result
            for change in answer.changes[:MAX_FRONT_CHANGES]
            if (result := apply_change(repo, change)) is not None
        ]
        session.commit()
        if not applied:
            return MemoriaReply(replies.NO_PROFILE_CHANGES_REPLY, [])
        return MemoriaReply(replies.front_changes_summary(applied, repo.list_fronts()), [])

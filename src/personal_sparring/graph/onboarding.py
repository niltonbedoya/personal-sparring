"""Onboarding interview (D4, S5), driven by `User.onboarding_step`.

Steps: 0 not started -> welcome + Q1 (role/context); 1 -> Q2 (active fronts with weight
and status); 2 -> Q3 (life priorities); 3 -> Q4 (cognitive style / coping bias); 4 ->
state `activo` + deterministic summary. Questions and replies are deterministic; the
only LLM call extracts fronts from the fenced step-2 answer (nothing else is sent).
Answers are stored in `UserProfile` / `ActiveFront` and reach later LLM turns only
through the D2 whitelists: `role_context` and `notes` are in no whitelist at all.
"""

from __future__ import annotations

from personal_sparring.domain.models import ConversationState, FrontWeight
from personal_sparring.graph import replies
from personal_sparring.graph.prompts import FRONTS_EXTRACTION_SYSTEM_PROMPT, fence_user_input
from personal_sparring.graph.schemas import FrontsExtraction
from personal_sparring.llm.base import LLMClient, LLMError, Message, complete_structured
from personal_sparring.persistence.repositories import TenantRepository

STEP_ROLE = 1
STEP_FRONTS = 2
STEP_PRIORITIES = 3
STEP_STYLE = 4
STEP_DONE = 5

MAX_EXTRACTED_FRONTS = 15
FRONT_NAME_MAX_CHARS = 80
FRONT_STATUS_MAX_CHARS = 200
FRONTS_NOTE_LABEL = "Frentes (entrevista inicial): "


def start(repo: TenantRepository) -> str:
    """Welcome + Q1; (re)starts the interview."""
    repo.set_onboarding_step(STEP_ROLE)
    return replies.WELCOME_REPLY


def finish(repo: TenantRepository) -> None:
    """End the interview (last answer or `/saltar`): the user becomes `activo`."""
    repo.set_onboarding_step(STEP_DONE)
    repo.set_state(ConversationState.ACTIVE)


def answer(repo: TenantRepository, llm: LLMClient, text: str) -> str:
    """Store the answer of the current step and return the next question or summary."""
    step = repo.get_user().onboarding_step
    answer_text = text.strip()
    if step == STEP_ROLE:
        repo.upsert_profile(role_context=answer_text)
        repo.set_onboarding_step(STEP_FRONTS)
        return replies.ONBOARDING_Q2
    if step == STEP_FRONTS:
        _store_fronts(repo, llm, answer_text)
        repo.set_onboarding_step(STEP_PRIORITIES)
        return replies.ONBOARDING_Q3
    if step == STEP_PRIORITIES:
        repo.upsert_profile(life_priorities=answer_text)
        repo.set_onboarding_step(STEP_STYLE)
        return replies.ONBOARDING_Q4
    if step == STEP_STYLE:
        repo.upsert_profile(cognitive_style=answer_text)
        finish(repo)
        return replies.onboarding_summary(repo.get_profile(), repo.list_fronts())
    # Step 0 (or an unexpected value): the message is a greeting, not an answer.
    return start(repo)


def _extract(llm: LLMClient, text: str) -> FrontsExtraction | None:
    messages = [
        Message("system", FRONTS_EXTRACTION_SYSTEM_PROMPT),
        Message("user", fence_user_input(text)),
    ]
    try:
        return complete_structured(llm, messages, FrontsExtraction, purpose="onboarding")
    except LLMError:
        # Provider down, offline or unusable output: one provider call at most per failure;
        # the raw answer is kept so nothing the user wrote is lost.
        return None


def _store_fronts(repo: TenantRepository, llm: LLMClient, text: str) -> None:
    extraction = _extract(llm, text) if text else None
    stored = 0
    for front in (extraction.fronts if extraction else [])[:MAX_EXTRACTED_FRONTS]:
        name = " ".join(front.name.split())[:FRONT_NAME_MAX_CHARS]
        if not name:
            continue
        repo.upsert_front(
            name,
            weight=FrontWeight(front.weight),
            status=front.status.strip()[:FRONT_STATUS_MAX_CHARS],
        )
        stored += 1
    if stored == 0 and text:
        profile = repo.get_profile()
        notes = profile.notes if profile else ""
        repo.upsert_profile(notes="\n".join(filter(None, [notes, FRONTS_NOTE_LABEL + text])))

"""The six graph nodes (S11).

`orquestador` routes (D1); `laboral` and `personal` answer with the D3 structured cases,
general mode or the D4 onboarding interview; `auditor` gates every LLM reply (D5) and
sends rejected drafts back to their specialist through a graph edge (max 2 retries).
`memoria` drafts chronicle proposals, resolves them only on explicit approval and applies
front changes (D6); `reminder` reads reminder requests with the LLM and validates,
stores and confirms them deterministically (D7).
Every node emits one sanitized `graph.node` log event.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import wraps

from personal_sparring.domain.models import ConversationState, FrontWeight, ReminderStatus
from personal_sparring.graph import audit, memoria, memory_commands, onboarding, replies
from personal_sparring.graph.context import (
    HISTORY_TURNS,
    SUMMARY_HISTORY_TURNS,
    CaseContext,
    build_laboral_context,
    build_personal_context,
    last_llm_node,
)
from personal_sparring.graph.prompts import (
    AUDIT_FEEDBACK_HEADER,
    AUDITOR_SYSTEM_PROMPT,
    CASE_B_SYSTEM_PROMPT,
    LABORAL_CONVERSATION_PROMPT,
    LABORAL_SYSTEM_PROMPT,
    PERSONAL_CONVERSATION_PROMPT,
    PERSONAL_SYSTEM_PROMPT,
    SUMMARY_RULE,
    fence_audit_notes,
    fence_candidate_reply,
)
from personal_sparring.graph.reminders import ReminderFlow
from personal_sparring.graph.routing import (
    Action,
    RouteDecision,
    Target,
    classify_intent,
    decision_from_intent,
    route_turn,
    structured_or_none,
)
from personal_sparring.graph.schemas import AuditVerdict, CaseAResponse, CaseBResponse
from personal_sparring.graph.state import GraphDeps, TurnState
from personal_sparring.llm.base import LLMError, Message
from personal_sparring.observability.logging import hash_user_id, log_event
from personal_sparring.persistence.repositories import TenantRepository

logger = logging.getLogger("personal_sparring.graph")

UNKNOWN_ACTION_REPLY = "No reconozco esa acción. Escríbeme lo que necesites."
APPROVED = audit.APPROVED
REJECTED = audit.REJECTED
CASE_A = audit.CASE_A
CASE_B = audit.CASE_B
GENERAL = audit.GENERAL
END_ROUTE = "end"
# Turns that keep `esperando_confirmacion_bitacora`: the text confirmation itself and the
# chronicle buttons (an invalid button press changes nothing, state included).
_CONFIRMATION_ACTIONS = frozenset(
    {Action.CHRONICLE_APPROVE, Action.CHRONICLE_DISCARD, Action.CHRONICLE_CALLBACK}
)

_MEMORY_COMMANDS = frozenset(
    {Action.MEMORY_LIST, Action.PENDING_LIST, Action.PENDING_DONE, Action.MEMORY_FORGET}
)

NodeFn = Callable[[TurnState], TurnState]


def instrumented(name: str, fn: NodeFn) -> NodeFn:
    """Log node name, hashed user, duration and outcome; never text or exception messages."""

    @wraps(fn)
    def wrapper(state: TurnState) -> TurnState:
        started = time.perf_counter()
        outcome = "ok"
        try:
            result = fn(state)
            if "reply" in result:
                result = {**result, "reply_node": name}
            return result
        except Exception as exc:
            outcome = f"error:{type(exc).__name__}"
            raise
        finally:
            log_event(
                logger,
                "graph.node",
                node=name,
                user=hash_user_id(state["user_id"]),
                outcome=outcome,
                duration_ms=round((time.perf_counter() - started) * 1000),
            )

    return wrapper


def with_audit_feedback(messages: list[Message], reasons: list[str]) -> list[Message]:
    """On a retry, insert the auditor's notes right before the fenced current message.

    The notes may echo untrusted text (the auditor saw the user's message), so they
    travel fenced in `<audit_notes>` and the system prompt treats them as data.
    """
    if not reasons:
        return messages
    notes = "\n".join(f"- {reason}" for reason in reasons)
    note = Message("user", f"{AUDIT_FEEDBACK_HEADER}\n{fence_audit_notes(notes)}")
    return [*messages[:-1], note, messages[-1]]


class Nodes:
    def __init__(self, deps: GraphDeps) -> None:
        self.deps = deps

    # ------------------------------------------------------------------ orquestador
    def orquestador(self, state: TurnState) -> TurnState:
        text = state.get("text", "")
        with self.deps.session_factory() as session:
            repo = TenantRepository(session, state["user_id"])
            user_state = repo.get_user().state
            awaiting_time = bool(repo.list_reminders([ReminderStatus.AWAITING_TIME]))
        decision = route_turn(
            text=text,
            callback_data=state.get("callback_data"),
            state=user_state,
            has_awaiting_time_reminder=awaiting_time,
        )
        if user_state == ConversationState.AWAITING_CHRONICLE and decision.action not in (
            _CONFIRMATION_ACTIONS
        ):
            # S8: a yes/no word confirms a proposal only on the turn right after it. Any
            # other turn ends that window first; the proposal stays pending for its buttons.
            with self.deps.session_factory() as session:
                TenantRepository(session, state["user_id"]).set_state(ConversationState.ACTIVE)
        update: TurnState = {
            "intent": None,
            "topic_closed": False,
            "summary": False,
            "needs_audit": False,
        }
        wants_summary = decision.action is Action.SUMMARY
        if decision.target is Target.CLASSIFY:
            classification = classify_intent(self.deps.llm, text)
            decision = decision_from_intent(classification)
            if classification is not None:
                update["intent"] = classification.intent
                update["topic_closed"] = classification.topic_closed
                # A closed topic ends the conversation with its summary (conversation style).
                # Reminders and profile changes are never summaries.
                conversation = decision.target in (Target.LABORAL, Target.PERSONAL)
                closing = self.conversational and classification.topic_closed
                wants_summary = (conversation and classification.wants_summary) or (
                    closing and decision.action in (Action.CASE_A, Action.CASE_B)
                )
        if wants_summary:
            decision = self._summary_decision(state["user_id"], decision)
            if decision.target is Target.REPLY:
                return {
                    **update,
                    "route": END_ROUTE,
                    "action": decision.action.value,
                    "reply": replies.NOTHING_TO_SUMMARIZE_REPLY,
                }
            update["summary"] = True
        if decision.target is Target.REPLY:
            reply = replies.HELP_REPLY if decision.action is Action.HELP else UNKNOWN_ACTION_REPLY
            return {**update, "route": END_ROUTE, "action": decision.action.value, "reply": reply}
        return {**update, "route": decision.target.value, "action": decision.action.value}

    @property
    def conversational(self) -> bool:
        return self.deps.settings.reply_style == "conversation"

    def _summary_decision(self, user_id: str, decision: RouteDecision) -> RouteDecision:
        """Where the end-of-topic summary goes. A classified laboral/personal message keeps
        its node; `/resumen` (or a summary request classified as general) follows the
        latest LLM reply's node, and with no conversation at all there is nothing to
        summarize (REPLY)."""
        target = decision.target
        if decision.action is Action.SUMMARY or target not in (Target.LABORAL, Target.PERSONAL):
            with self.deps.session_factory() as session:
                node = last_llm_node(TenantRepository(session, user_id))
            if node is None:
                return RouteDecision(Target.REPLY, Action.SUMMARY)
            target = Target(node)
        if target is Target.PERSONAL:
            return RouteDecision(Target.PERSONAL, Action.CASE_B)
        return RouteDecision(Target.LABORAL, Action.CASE_A)

    def _history_turns(self, state: TurnState) -> int:
        return SUMMARY_HISTORY_TURNS if state.get("summary") else HISTORY_TURNS

    def _is_conversation_turn(self, state: TurnState) -> bool:
        return self.conversational and not state.get("summary")

    def _conversation_reply(self, context: CaseContext, prompt: str, state: TurnState):
        text = state.get("text", "")
        messages = with_audit_feedback(
            context.to_messages(prompt, text), state.get("audit_reasons") or []
        )
        purpose = context.case
        return {
            "reply": self.deps.llm.complete(messages, purpose=purpose),
            "reply_kind": GENERAL,
            "structured": None,
            "attempt": state.get("attempt", 0) + 1,
            "needs_audit": True,
        }

    # ---------------------------------------------------------------------- laboral
    def laboral(self, state: TurnState) -> TurnState:
        text = state.get("text", "")
        with self.deps.session_factory() as session:
            context = build_laboral_context(
                TenantRepository(session, state["user_id"]),
                current_text=text,
                history_turns=self._history_turns(state),
                now=self.deps.clock(),
            )
        if self._is_conversation_turn(state):
            return self._conversation_reply(context, LABORAL_CONVERSATION_PROMPT, state)
        system = LABORAL_SYSTEM_PROMPT
        if state.get("summary"):
            system = f"{system} {SUMMARY_RULE}"
        messages = with_audit_feedback(
            context.to_messages(system, text), state.get("audit_reasons") or []
        )
        answer = structured_or_none(self.deps.llm, messages, CaseAResponse, purpose="laboral")
        return {
            "reply": replies.render_case_a(answer) if answer else "",
            "reply_kind": CASE_A,
            "structured": answer.model_dump() if answer else None,
            "attempt": state.get("attempt", 0) + 1,
            "needs_audit": True,
        }

    # --------------------------------------------------------------------- personal
    def personal(self, state: TurnState) -> TurnState:
        action = state.get("action")
        text = state.get("text", "")
        if action in (Action.START, Action.ONBOARDING, Action.SKIP_ONBOARDING):
            # Onboarding replies are deterministic: they skip the auditor (D4).
            with self.deps.session_factory() as session:
                repo = TenantRepository(session, state["user_id"])
                if action == Action.SKIP_ONBOARDING:
                    onboarding.finish(repo)
                    return {"reply": replies.SKIP_ONBOARDING_REPLY, "needs_audit": False}
                if action == Action.ONBOARDING:
                    reply = onboarding.answer(repo, self.deps.llm, text)
                    return {"reply": reply, "needs_audit": False}
                if repo.get_user().state == ConversationState.ONBOARDING:
                    return {"reply": onboarding.start(repo), "needs_audit": False}
            return {"reply": replies.ACTIVE_GREETING_REPLY, "needs_audit": False}
        with self.deps.session_factory() as session:
            context = build_personal_context(
                TenantRepository(session, state["user_id"]),
                current_text=text,
                history_turns=self._history_turns(state),
            )
        reasons = state.get("audit_reasons") or []
        attempt = state.get("attempt", 0) + 1
        if action == Action.CASE_B and self._is_conversation_turn(state):
            return self._conversation_reply(context, PERSONAL_CONVERSATION_PROMPT, state)
        if action == Action.CASE_B:
            system = CASE_B_SYSTEM_PROMPT
            if state.get("summary"):
                system = f"{system} {SUMMARY_RULE}"
            messages = with_audit_feedback(context.to_messages(system, text), reasons)
            answer = structured_or_none(self.deps.llm, messages, CaseBResponse, purpose="personal")
            return {
                "reply": replies.render_case_b(answer) if answer else "",
                "reply_kind": CASE_B,
                "structured": answer.model_dump() if answer else None,
                "attempt": attempt,
                "needs_audit": True,
            }
        # General mode (general intent, low confidence or unusable classification).
        messages = with_audit_feedback(context.to_messages(PERSONAL_SYSTEM_PROMPT, text), reasons)
        return {
            "reply": self.deps.llm.complete(messages, purpose="personal"),
            "reply_kind": GENERAL,
            "structured": None,
            "attempt": attempt,
            "needs_audit": True,
        }

    # ---------------------------------------------------------------------- memoria
    def memoria(self, state: TurnState) -> TurnState:
        action = state.get("action")
        if action in _MEMORY_COMMANDS:
            text = state.get("text", "")
            with self.deps.session_factory() as session:
                repo = TenantRepository(session, state["user_id"])
                if action == Action.MEMORY_LIST:
                    reply = memory_commands.list_memory(repo)
                elif action == Action.PENDING_LIST:
                    reply = memory_commands.list_memory(repo, pending_only=True)
                elif action == Action.PENDING_DONE:
                    reply = memory_commands.mark_done(repo, text)
                else:
                    reply = memory_commands.forget(repo, text)
            return {"reply": reply, "needs_audit": False}
        if action == Action.STATUS_CHECK:
            with self.deps.session_factory() as session:
                fronts = TenantRepository(session, state["user_id"]).list_fronts()
            reply = replies.status_check_reply(fronts, now=self.deps.clock())
            return {"reply": reply, "needs_audit": False}
        if action in (Action.PROFILE, Action.FRONTS):
            with self.deps.session_factory() as session:
                repo = TenantRepository(session, state["user_id"])
                fronts = repo.list_fronts()
                if action == Action.FRONTS:
                    reply = replies.fronts_summary(fronts)
                else:
                    reply = replies.profile_summary(repo.get_profile(), len(fronts))
            return {"reply": reply, "needs_audit": False}
        factory, llm, user_id = self.deps.session_factory, self.deps.llm, state["user_id"]
        text = state.get("text", "")
        if action == Action.CHRONICLE_COMMAND:
            result = memoria.propose(factory, llm, user_id, text)
        elif action == Action.CHRONICLE_CALLBACK:
            result = memoria.resolve_callback(factory, user_id, state.get("callback_data") or "")
        elif action == Action.CHRONICLE_APPROVE:
            result = memoria.resolve_latest(factory, user_id, memoria.SAVE)
        elif action == Action.CHRONICLE_DISCARD:
            result = memoria.resolve_latest(factory, user_id, memoria.DISCARD)
        else:  # Action.PROFILE_UPDATE: free text classified as `memoria`
            result = memoria.change_fronts(factory, llm, user_id, text)
        # Deterministic replies: never audited, logged as `memoria/static`.
        return {"reply": result.reply, "buttons": result.buttons, "needs_audit": False}

    # --------------------------------------------------------------------- reminder
    def reminder(self, state: TurnState) -> TurnState:
        action = state.get("action")
        flow = ReminderFlow(
            self.deps.session_factory,
            self.deps.llm,
            state["user_id"],
            now=self.deps.clock(),
            fallback_zone=self.deps.settings.tz,
        )
        text = state.get("text", "")
        if action == Action.REMINDERS_COMMAND:
            reply = flow.list_pending()
        elif action == Action.CANCEL_REMINDER:
            reply = flow.cancel(text)
        elif action == Action.AWAITING_TIME:
            reply = flow.follow_up(text)
        else:  # Action.REMINDER_REQUEST: free text classified as `reminder`
            reply = flow.request(text)
        # Deterministic replies: never audited, logged as `reminder/static`.
        return {"reply": reply, "needs_audit": False}

    # ---------------------------------------------------------------------- auditor
    def auditor(self, state: TurnState) -> TurnState:
        kind = state.get("reply_kind") or GENERAL
        reply = state.get("reply", "")
        text = state.get("text", "")
        attempt = max(state.get("attempt", 1), 1)
        with self.deps.session_factory() as session:
            repo = TenantRepository(session, state["user_id"])
            fronts = repo.list_fronts()
            # Same context the specialist saw (the node that wrote the draft decides).
            turns = self._history_turns(state)
            if state.get("route") == Target.LABORAL.value:
                context = build_laboral_context(
                    repo, current_text=text, history_turns=turns, now=self.deps.clock()
                )
            else:
                context = build_personal_context(repo, current_text=text, history_turns=turns)

        codes = audit.deterministic_checks(
            kind=kind,
            structured=state.get("structured"),
            reply=reply,
            front_names=[front.name for front in fronts],
            active_front_names=[f.name for f in fronts if f.weight != FrontWeight.RELEASED],
        )
        llm_reasons: list[str] = []
        degraded = False
        if not codes:
            try:
                verdict = self._llm_verdict(context, text, reply)
            except LLMError:
                # Provider down: deterministic result only, and no further calls this
                # turn (the draft already passed the deterministic checks).
                verdict, degraded = None, True
            if verdict is None and not degraded:
                codes = [audit.AUDIT_UNPARSEABLE]  # fail closed, never approve blind
            elif verdict is not None and verdict.verdict == REJECTED:
                codes, llm_reasons = [audit.LLM_REJECTED], verdict.reasons

        approved = not codes
        retry = not approved and attempt < audit.MAX_SPECIALIST_ATTEMPTS
        log_event(
            logger,
            "graph.audit",
            user=hash_user_id(state["user_id"]),
            kind=kind,
            verdict=APPROVED if approved else REJECTED,
            attempt=attempt,
            retries=attempt - 1,
            reason_codes=codes,
            degraded=degraded,
            fallback=not approved and not retry,
        )
        update: TurnState = {
            "audit_verdict": APPROVED if approved else REJECTED,
            "audit_retry": retry,
            "audit_degraded": degraded,
        }
        if approved:
            return update
        if retry:
            return {**update, "audit_reasons": audit.feedback(codes, llm_reasons)}
        # Retries exhausted: a safe deterministic reply that is not LLM conversation.
        return {**update, "reply": replies.AUDIT_FALLBACK_REPLY, "needs_audit": False}

    def _llm_verdict(self, context: CaseContext, text: str, reply: str) -> AuditVerdict | None:
        """Tone, grounding and injection obedience.

        The auditor sees exactly what the specialist saw (case whitelist data and the
        same fenced history, so follow-ups are grounded), plus the fenced draft. One call,
        no repair: None means an unusable verdict; provider failures raise `LLMError`.
        """
        messages = [
            *context.to_messages(AUDITOR_SYSTEM_PROMPT, text),
            Message("user", fence_candidate_reply(reply)),
        ]
        return structured_or_none(
            self.deps.llm, messages, AuditVerdict, purpose="auditor", attempts=1
        )

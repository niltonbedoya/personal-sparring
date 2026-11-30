"""S11 + D1/D2 through the graph: 6-node topology, routing, contexts, auditor, node logs."""

from __future__ import annotations

import pytest
from sqlmodel import Session

from personal_sparring.domain.models import (
    ChronicleCategory,
    ConversationState,
    FrontWeight,
    ReminderStatus,
)
from personal_sparring.graph.builder import (
    FALLBACK_REPLY,
    NOT_CONFIGURED_REPLY,
    UNKNOWN_ACTION_REPLY,
)
from personal_sparring.graph.replies import (
    ACTIVE_GREETING_REPLY,
    CHRONICLE_NOT_ENOUGH_REPLY,
    CHRONICLE_NOT_FOUND_REPLY,
    CHRONICLE_SAVED_REPLY,
    HELP_REPLY,
    NO_FRONTS_REPLY,
    NO_PROFILE_CHANGES_REPLY,
    NO_PROFILE_REPLY,
    REMINDERS_EMPTY_REPLY,
    SKIP_ONBOARDING_REPLY,
    WELCOME_REPLY,
)
from personal_sparring.llm.base import LLMError, LLMUnavailableError, OfflineLLM
from personal_sparring.observability.logging import JsonFormatter, hash_user_id
from tests.graph_support import (
    approved,
    case_a,
    case_b,
    intent,
    node_events,
    profile_update,
    reminder_extraction,
)
from tests.graph_support import prompt as prompt_of

NODES = {"orquestador", "laboral", "personal", "memoria", "reminder", "auditor"}


# -------------------------------------------------------------------- topology (S11)
def test_graph_has_exactly_the_six_contract_nodes(make):
    nodes = set(make().runner.graph.get_graph().nodes) - {"__start__", "__end__"}
    assert nodes == NODES


# ------------------------------------------------------- deterministic routes (no LLM)
def test_onboarding_free_text_gets_welcome_without_llm(make):
    h = make()
    user_id = h.user(state=ConversationState.ONBOARDING)
    out = h.turn(user_id, "soy ingeniera")
    assert out.reply == WELCOME_REPLY
    assert "/saltar" in WELCOME_REPLY
    assert out.buttons == []
    assert h.llm.calls == []
    assert h.state_of(user_id) == ConversationState.ONBOARDING


def test_start_command_gets_a_short_greeting_for_active_user(make):
    h = make()
    user_id = h.user()
    assert h.turn(user_id, "/start").reply == ACTIVE_GREETING_REPLY
    assert h.llm.calls == []
    assert h.state_of(user_id) == ConversationState.ACTIVE


def test_skip_during_onboarding_activates_user(make):
    h = make()
    user_id = h.user(state=ConversationState.ONBOARDING)
    assert h.turn(user_id, "/saltar").reply == SKIP_ONBOARDING_REPLY
    assert h.state_of(user_id) == ConversationState.ACTIVE
    assert h.llm.calls == []


@pytest.mark.parametrize("command", ["/ayuda", "/help", "/AYUDA@SparringBot"])
def test_help_lists_every_command(make, command):
    h = make()
    out = h.turn(h.user(), command)
    assert out.reply == HELP_REPLY
    listed_commands = ("/bitacora", "/recordatorios", "/cancelar", "/perfil", "/frentes")
    for listed in (*listed_commands, "/ayuda", "/saltar"):
        assert listed in HELP_REPLY
    assert h.llm.calls == []


def test_unknown_callback_is_answered_by_the_orchestrator(make):
    h = make()
    assert h.turn(h.user(), callback_data="weird:1").reply == UNKNOWN_ACTION_REPLY
    assert h.llm.calls == []


def test_profile_command_summarizes_the_profile_without_llm(make):
    h = make()
    user_id = h.user()
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.upsert_profile(
            role_context="Consultora independiente",
            professional_biases=["sobreingeniería"],
            life_priorities="salud y familia",
            cognitive_style="analítico",
        )
        repo.upsert_front("Proyecto Alfa")
    reply = h.turn(user_id, "/perfil").reply
    for expected in ("Consultora independiente", "sobreingeniería", "salud y familia", "analítico"):
        assert expected in reply
    assert "1" in reply  # number of active fronts
    assert h.llm.calls == []


def test_profile_command_without_profile(make):
    h = make()
    assert h.turn(h.user(), "/perfil").reply == NO_PROFILE_REPLY


def test_fronts_command_lists_fronts_by_weight_without_llm(make):
    h = make()
    user_id = h.user()
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.upsert_front("Zeta", weight=FrontWeight.HIGH, status="en curso", next_milestone="demo")
        repo.upsert_front("Alfa", weight=FrontWeight.LOW, status="pausado")
    reply = h.turn(user_id, "/frentes").reply
    assert reply.index("Zeta") < reply.index("Alfa")
    for expected in ("alto", "en curso", "demo", "bajo", "pausado"):
        assert expected in reply
    assert h.llm.calls == []


def test_fronts_command_without_fronts(make):
    h = make()
    assert h.turn(h.user(), "/frentes").reply == NO_FRONTS_REPLY


def _seed_pending_proposal(h, user_id: str) -> str:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        proposal = repo.create_proposal(
            category=ChronicleCategory.KEY_DECISIONS, title="t", summary="s"
        )
        return proposal.id


@pytest.mark.parametrize(
    ("state", "text", "callback", "expected_reply"),
    [
        (ConversationState.ACTIVE, "/bitacora", None, CHRONICLE_NOT_ENOUGH_REPLY),
        (ConversationState.AWAITING_CHRONICLE, "", "chronicle:save:{id}", CHRONICLE_SAVED_REPLY),
        (ConversationState.ACTIVE, "", "chronicle:save:bad", CHRONICLE_NOT_FOUND_REPLY),
        (ConversationState.AWAITING_CHRONICLE, "Sí", None, CHRONICLE_SAVED_REPLY),
    ],
)
def test_chronicle_routes_reach_memoria_deterministically(
    make, graph_logs, state, text, callback, expected_reply
):
    """D1 rules 1, 2 and 4 route straight to `memoria`: no intent call, no auditor."""
    h = make()
    user_id = h.user(state=state)
    proposal_id = _seed_pending_proposal(h, user_id)
    data = callback.format(id=proposal_id) if callback else None
    out = h.turn(user_id, text, callback_data=data)
    assert out.reply == expected_reply
    assert h.llm.calls == []
    assert _visited(graph_logs) == ["orquestador", "memoria"]


def test_reminders_command_lists_without_llm(make):
    h = make()
    assert h.turn(h.user(), "/recordatorios").reply == REMINDERS_EMPTY_REPLY
    assert h.llm.calls == []


def test_reminder_awaiting_time_routes_to_reminder_without_classification(make):
    h = make({"reminder": [reminder_extraction("llamar", "2099-12-08T10:00")]})
    user_id = h.user()
    with Session(h.engine) as session:
        reminder = h.repo(session, user_id).create_reminder(
            task="llamar", due_at=None, notify_at=None, status=ReminderStatus.AWAITING_TIME
        )
    out = h.turn(user_id, "el martes a las 10")
    assert out.reply.startswith("✅ Recordatorio programado: «llamar»")
    assert h.llm.purposes() == ["reminder"]
    with Session(h.engine) as session:
        stored = h.repo(session, user_id).get_reminder(reminder.id)
        assert stored.status == ReminderStatus.PENDING
        assert stored.due_at is not None


# ------------------------------------------------------------- free text (rule 6 + D2)
def _seed_persona(h, user_id: str) -> None:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.upsert_profile(
            professional_biases=["BIAS-MARK"],
            cognitive_style="COG-MARK",
            relational_dynamics="REL-MARK",
            life_priorities="PRIO-MARK",
        )
        repo.upsert_front("FRONT-MARK", weight=FrontWeight.HIGH)


def prompt(call) -> str:
    return "\n".join(m.content for m in call.messages)


def test_laboral_intent_calls_laboral_with_its_minimal_context(make):
    h = make({"intent": [intent("laboral")], "laboral": [case_a()], "auditor": [approved()]})
    user_id = h.user()
    _seed_persona(h, user_id)
    out = h.turn(user_id, "¿Acepto otro cliente?")
    assert out.reply.startswith("🧊 Destilado en frío")
    assert h.llm.purposes() == ["intent", "laboral", "auditor"]
    call = h.llm.calls[1]
    prompt = prompt_of(call)
    assert "FRONT-MARK" in prompt and "BIAS-MARK" in prompt
    for forbidden in ("COG-MARK", "REL-MARK", "PRIO-MARK"):
        assert forbidden not in prompt
    # The schema instruction follows the fenced current message.
    assert call.messages[-2].content == "<user_input>\n¿Acepto otro cliente?\n</user_input>"


def test_personal_intent_calls_personal_with_its_minimal_context(make):
    h = make({"intent": [intent("personal")], "personal": [case_b()], "auditor": [approved()]})
    user_id = h.user()
    _seed_persona(h, user_id)
    assert h.turn(user_id, "Discutí con mi hermano").reply.startswith("🔍 Hechos")
    assert h.llm.purposes() == ["intent", "personal", "auditor"]
    prompt = prompt_of(h.llm.calls[1])
    assert "COG-MARK" in prompt and "REL-MARK" in prompt and "PRIO-MARK" in prompt
    assert "BIAS-MARK" not in prompt and "FRONT-MARK" not in prompt


@pytest.mark.parametrize(
    "intent_responder",
    [
        [intent("general")],
        [intent("laboral", confidence=0.3)],
        ["garbage", "more garbage"],
    ],
    ids=["general", "low-confidence", "invalid-output"],
)
def test_general_low_confidence_or_invalid_classification_go_to_personal(make, intent_responder):
    h = make(
        {"intent": intent_responder, "personal": ["Respuesta general"], "auditor": [approved()]}
    )
    assert h.turn(h.user(), "hola").reply == "Respuesta general"
    assert h.llm.purposes()[-2:] == ["personal", "auditor"]
    assert "laboral" not in h.llm.purposes()


@pytest.mark.parametrize(
    ("error", "expected_reply"),
    [(LLMError("down"), FALLBACK_REPLY), (LLMUnavailableError("off"), NOT_CONFIGURED_REPLY)],
    ids=["llm-error", "llm-unavailable"],
)
def test_classifier_transport_failure_replies_without_a_second_provider_call(
    make, error, expected_reply
):
    def boom(_messages):
        raise error

    h = make({"intent": boom, "personal": ["never used"]})
    assert h.turn(h.user(), "hola").reply == expected_reply
    assert h.llm.purposes() == ["intent"]


def test_classifier_invalid_output_still_falls_back_to_personal(make):
    h = make(
        {
            "intent": ["garbage", "more garbage"],
            "personal": ["Respuesta general"],
            "auditor": [approved()],
        }
    )
    assert h.turn(h.user(), "hola").reply == "Respuesta general"
    assert h.llm.purposes() == ["intent", "intent", "personal", "auditor"]


def test_memoria_intent_without_detected_changes_changes_nothing(make):
    h = make({"intent": [intent("memoria")], "memoria": [profile_update()]})
    user_id = h.user()
    assert h.turn(user_id, "ya cerré el Proyecto Alfa").reply == NO_PROFILE_CHANGES_REPLY
    assert h.llm.purposes() == ["intent", "memoria"]
    with Session(h.engine) as session:
        assert h.repo(session, user_id).list_fronts() == []


def test_reminder_intent_schedules_a_reminder(make):
    h = make(
        {"intent": [intent("reminder")], "reminder": [reminder_extraction("llamar a Ana", None)]}
    )
    user_id = h.user()
    out = h.turn(user_id, "recuérdame llamar a Ana")
    assert out.reply.startswith("⏰ ¿Cuándo quieres que te recuerde «llamar a Ana»?")
    assert h.llm.purposes() == ["intent", "reminder"]
    with Session(h.engine) as session:
        [stored] = h.repo(session, user_id).list_reminders()
        assert stored.status == ReminderStatus.AWAITING_TIME


def test_topic_closed_is_carried_in_graph_state(make):
    h = make(
        {
            "intent": [intent("personal", topic_closed=True)],
            "personal": [case_b()],
            "auditor": [approved()],
        }
    )
    user_id = h.user()
    fresh = {"user_id": user_id, "chat_id": 1001, "text": "ya está, gracias"}
    result = h.runner.graph.invoke(fresh, config={"configurable": {"thread_id": user_id}})
    assert result["topic_closed"] is True
    assert result["intent"] == "personal"


# ---------------------------------------------------------------- auditor + node logs
def _visited(records) -> list[str]:
    return [event["node"] for event in node_events(records)]


@pytest.mark.parametrize(
    ("script", "expected_path"),
    [
        (
            {
                "intent": [intent("laboral")],
                "laboral": [case_a(frentes_referenciados=[])],
                "auditor": [approved()],
            },
            ["orquestador", "laboral", "auditor"],
        ),
        (
            {"intent": [intent("general")], "personal": ["r"], "auditor": [approved()]},
            ["orquestador", "personal", "auditor"],
        ),
    ],
    ids=["laboral", "personal"],
)
def test_llm_replies_pass_through_the_auditor(make, graph_logs, script, expected_path):
    h = make(script)
    user_id = h.user()
    fresh = {"user_id": user_id, "chat_id": 1001, "text": "hola"}
    result = h.runner.graph.invoke(fresh, config={"configurable": {"thread_id": user_id}})
    assert result["audit_verdict"] == "APPROVED"
    assert result["reply"]
    assert _visited(graph_logs) == expected_path


@pytest.mark.parametrize(
    ("text", "expected_path"),
    [
        ("/ayuda", ["orquestador"]),
        ("/perfil", ["orquestador", "memoria"]),
        ("/recordatorios", ["orquestador", "reminder"]),
        ("/start", ["orquestador", "personal"]),
    ],
)
def test_deterministic_replies_skip_the_auditor(make, graph_logs, text, expected_path):
    h = make()
    h.turn(h.user(), text)
    assert _visited(graph_logs) == expected_path


def test_every_node_logs_sanitized_metadata_only(make, graph_logs):
    secret_text = "mi secreto PRIVADO-123"
    h = make(
        {
            "intent": [intent("laboral")],
            "laboral": [case_a(destilado="respuesta PRIVADA-456", frentes_referenciados=[])],
            "auditor": [approved()],
        }
    )
    user_id = h.user()
    h.turn(user_id, secret_text)
    events = node_events(graph_logs)
    assert [e["node"] for e in events] == ["orquestador", "laboral", "auditor"]
    for event in events:
        assert event["user"] == hash_user_id(user_id)
        assert event["outcome"] == "ok"
        assert isinstance(event["duration_ms"], int) and event["duration_ms"] >= 0
    formatted = "\n".join(JsonFormatter().format(r) for r in graph_logs)
    assert "PRIVADO-123" not in formatted
    assert "PRIVADA-456" not in formatted
    assert user_id not in formatted


def test_failing_node_logs_error_type_and_runner_falls_back(make, graph_logs):
    def boom(_messages):
        raise RuntimeError("secret detail")

    h = make({"intent": [intent("laboral")], "laboral": boom})
    out = h.turn(h.user(), "hola")
    assert out.reply == FALLBACK_REPLY
    laboral = [e for e in node_events(graph_logs) if e["node"] == "laboral"]
    assert laboral[0]["outcome"] == "error:RuntimeError"
    formatted = "\n".join(JsonFormatter().format(r) for r in graph_logs)
    assert "secret detail" not in formatted


def test_offline_llm_on_free_text_replies_with_configuration_notice(make):
    h = make(llm=OfflineLLM())
    assert h.turn(h.user(), "hola").reply == NOT_CONFIGURED_REPLY


def test_offline_llm_does_not_affect_deterministic_routes(make):
    h = make(llm=OfflineLLM())
    user_id = h.user(state=ConversationState.ONBOARDING)
    assert h.turn(user_id, "hola").reply == WELCOME_REPLY
    assert h.turn(user_id, "/ayuda").reply == HELP_REPLY


@pytest.mark.parametrize(
    ("text", "script", "node", "llm_generated"),
    [
        ("/perfil", {}, "memoria", False),
        ("/ayuda", {}, "orquestador", False),
        ("/start", {}, "personal", False),
        (
            "hola",
            {
                "intent": [intent("laboral")],
                "laboral": [case_a(frentes_referenciados=[])],
                "auditor": [approved()],
            },
            "laboral",
            True,
        ),
        (
            "hola",
            {"intent": [intent("general")], "personal": ["r"], "auditor": [approved()]},
            "personal",
            True,
        ),
    ],
)
def test_runner_reports_which_node_produced_the_reply(make, text, script, node, llm_generated):
    h = make(script)
    out = h.turn(h.user(), text)
    assert (out.node, out.llm_generated) == (node, llm_generated)
    assert (out.log_node == node) is llm_generated


def test_runner_fallback_is_not_marked_as_llm_reply(make):
    def boom(_messages):
        raise RuntimeError("x")

    h = make({"intent": [intent("laboral")], "laboral": boom})
    out = h.turn(h.user(), "hola")
    assert out.reply == FALLBACK_REPLY
    assert out.llm_generated is False

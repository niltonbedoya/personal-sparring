"""D2 / CLAUDE.md §10 end to end: deterministic replies (profile and fronts dumps) are
logged but never replayed into another case's LLM context through history."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from sqlmodel import Session, select

from personal_sparring.api.app import create_app
from personal_sparring.domain.models import ConversationLog, ConversationState, FrontWeight
from personal_sparring.graph.state import ONBOARDING_INPUT_NODE, TurnOutput
from personal_sparring.llm.base import FakeLLM
from personal_sparring.notifier import RecordingNotifier
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from tests.conftest import ALLOWED_CHAT, TEST_SECRET
from tests.graph_support import approved, case_a, case_b

HEADERS = {"X-Webhook-Secret": TEST_SECRET}
PROFILE_VALUES = ("COG-MARK", "REL-MARK", "PRIO-MARK", "ROLE-MARK", "BIAS-MARK")
FRONT_VALUES = ("FRONT-MARK", "STATUS-MARK", "MILESTONE-MARK")


def intent(name: str) -> str:
    return json.dumps({"intent": name, "confidence": 0.9, "topic_closed": False})


def setup(settings, script):
    llm = FakeLLM(script)
    notifier = RecordingNotifier()
    app = create_app(settings, llm=llm, notifier=notifier, checkpointer="memory")
    with Session(app.state.container.engine) as session:
        user = UserDirectory(session).create_for_chat(ALLOWED_CHAT, timezone="Europe/Madrid")
        repo = TenantRepository(session, user.id)
        repo.set_state(ConversationState.ACTIVE)
        repo.upsert_profile(
            role_context="ROLE-MARK",
            professional_biases=["BIAS-MARK"],
            life_priorities="PRIO-MARK",
            relational_dynamics="REL-MARK",
            cognitive_style="COG-MARK",
        )
        repo.upsert_front(
            "FRONT-MARK",
            weight=FrontWeight.HIGH,
            status="STATUS-MARK",
            next_milestone="MILESTONE-MARK",
        )
    return app, TestClient(app), llm, notifier


def post(client, update_id: int, text: str) -> None:
    payload = {"update_id": update_id, "chat_id": ALLOWED_CHAT, "text": text, "from_name": "T"}
    assert client.post("/webhook/telegram", json=payload, headers=HEADERS).status_code == 200


def prompt_of(call) -> str:
    return "\n".join(m.content for m in call.messages)


def test_profile_dump_never_reaches_the_laboral_llm(settings):
    _app, client, llm, notifier = setup(
        settings, {"intent": [intent("laboral")], "laboral": [case_a()], "auditor": [approved()]}
    )
    post(client, 1, "/perfil")
    assert "COG-MARK" in notifier.sent[0].text  # the user did see their profile
    post(client, 2, "¿Acepto otro cliente?")
    laboral = prompt_of(llm.calls[-1])
    assert llm.purposes() == ["intent", "laboral", "auditor"]
    for value in ("COG-MARK", "REL-MARK", "PRIO-MARK", "ROLE-MARK"):
        assert value not in laboral
    assert "/perfil" not in laboral


def test_fronts_dump_never_reaches_the_personal_llm(settings):
    _app, client, llm, notifier = setup(
        settings,
        {"intent": [intent("personal")], "personal": [case_b()], "auditor": [approved()]},
    )
    post(client, 1, "/frentes")
    assert "FRONT-MARK" in notifier.sent[0].text
    post(client, 2, "Discutí con mi hermano")
    personal = prompt_of(llm.calls[-1])
    for value in (*FRONT_VALUES, "BIAS-MARK"):
        assert value not in personal
    assert "/frentes" not in personal


def test_llm_conversation_turns_still_appear_in_history(settings):
    _app, client, llm, _notifier = setup(
        settings,
        {
            "intent": [intent("general"), intent("general")],
            "personal": ["PRIMERA-RESPUESTA", "segunda"],
            "auditor": lambda _messages: approved(),
        },
    )
    post(client, 1, "PRIMER-MENSAJE")
    post(client, 2, "segundo mensaje")
    second = [c for c in llm.calls if c.purpose == "personal"][-1].messages
    assert any(m.role == "user" and "PRIMER-MENSAJE" in m.content for m in second)
    assert any(m.role == "assistant" and m.content == "PRIMERA-RESPUESTA" for m in second)


def test_assistant_logs_record_the_producing_node(settings):
    app, client, _llm, _notifier = setup(
        settings, {"intent": [intent("laboral")], "laboral": [case_a()], "auditor": [approved()]}
    )
    post(client, 1, "/perfil")
    post(client, 2, "¿Acepto otro cliente?")
    with Session(app.state.container.engine) as session:
        nodes = session.exec(
            select(ConversationLog.node)
            .where(ConversationLog.role == "assistant")
            .order_by(ConversationLog.id)
        ).all()
    fixed = TurnOutput(reply="", buttons=[], node="memoria", llm_generated=False).log_node
    assert nodes == [fixed, "laboral"]


# ------------------------------------------------------- onboarding answers (D4 + D2)
def onboard_via_webhook(settings, script):
    """A brand-new user answers the whole interview through the webhook."""
    llm = FakeLLM(script)
    notifier = RecordingNotifier()
    app = create_app(settings, llm=llm, notifier=notifier, checkpointer="memory")
    client = TestClient(app)
    answers = ("hola", "ROLE-MARK", "FRONTS-RAW-MARK peso alto", "PRIO-MARK", "COG-MARK")
    for update_id, text in enumerate(answers, start=1):
        post(client, update_id, text)
    return app, client, llm


ONBOARDING_EXTRACTION = json.dumps(
    {"fronts": [{"name": "Alfa", "weight": "high", "status": "en curso"}]}
)


def test_onboarding_answers_never_reach_later_llm_turns_through_history(settings):
    _app, client, llm = onboard_via_webhook(
        settings,
        {
            "onboarding": [ONBOARDING_EXTRACTION],
            "intent": [intent("laboral"), intent("personal")],
            "laboral": [case_a(frentes_referenciados=["Alfa"])],
            "personal": [case_b()],
            "auditor": lambda _messages: approved(),
        },
    )
    post(client, 10, "¿Acepto otro cliente?")
    laboral = prompt_of(next(c for c in llm.calls if c.purpose == "laboral"))
    assert "Alfa" in laboral  # extracted front, through the laboral whitelist
    for value in ("ROLE-MARK", "FRONTS-RAW-MARK", "PRIO-MARK", "COG-MARK", "4/4"):
        assert value not in laboral
    post(client, 11, "Discutí con mi hermano")
    personal = prompt_of(next(c for c in llm.calls if c.purpose == "personal"))
    # Priorities and style reach Case B only through the personal whitelist (once each).
    assert personal.count("PRIO-MARK") == 1 and personal.count("COG-MARK") == 1
    for value in ("ROLE-MARK", "FRONTS-RAW-MARK", "1/4"):
        assert value not in personal


def test_onboarding_user_messages_are_tagged_out_of_the_conversation(settings):
    app, _client, _llm = onboard_via_webhook(settings, {"onboarding": [ONBOARDING_EXTRACTION]})
    with Session(app.state.container.engine) as session:
        logs = session.exec(select(ConversationLog).order_by(ConversationLog.id)).all()
    user_nodes = {log.node for log in logs if log.role == "user"}
    assistant_nodes = {log.node for log in logs if log.role == "assistant"}
    assert user_nodes == {ONBOARDING_INPUT_NODE}
    assert assistant_nodes == {"personal/static"}

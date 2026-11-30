"""D6: `topic_closed` only appends a deterministic `/bitacora` suggestion after audit.

It never drafts, proposes or saves anything (S8). Synthetic personas only.
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from personal_sparring.api.app import create_app
from personal_sparring.domain.models import ChronicleEntry, ChronicleProposal, ConversationState
from personal_sparring.graph.replies import (
    AUDIT_FALLBACK_REPLY,
    NO_PROFILE_CHANGES_REPLY,
    TOPIC_CLOSED_SUGGESTION,
    render_case_a,
    render_case_b,
)
from personal_sparring.graph.schemas import CaseAResponse, CaseBResponse
from personal_sparring.llm.base import FakeLLM, LLMError
from personal_sparring.notifier import RecordingNotifier
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from tests.conftest import ALLOWED_CHAT, TEST_SECRET
from tests.graph_support import approved, case_a, case_b, intent, profile_update, rejected
from tests.graph_support import prompt as prompt_of


def with_suggestion(reply: str) -> str:
    return f"{reply}\n\n{TOPIC_CLOSED_SUGGESTION}"


def nothing_chronicled(h) -> bool:
    with Session(h.engine) as session:
        no_proposals = session.exec(select(ChronicleProposal)).all() == []
        return no_proposals and session.exec(select(ChronicleEntry)).all() == []


CASE_B_REPLY = render_case_b(CaseBResponse.model_validate_json(case_b()))
CASE_A_REPLY = render_case_a(CaseAResponse.model_validate_json(case_a(frentes_referenciados=[])))


@pytest.mark.parametrize(
    ("name", "payload", "expected"),
    [
        ("personal", case_b(), CASE_B_REPLY),
        ("laboral", case_a(frentes_referenciados=[]), CASE_A_REPLY),
    ],
)
def test_closed_topic_appends_the_suggestion_after_the_audit(make, name, payload, expected):
    h = make(
        {
            "intent": [intent(name, topic_closed=True)],
            name: [payload],
            "auditor": [approved()],
        }
    )
    user_id = h.user()
    out = h.turn(user_id, "ya está decidido, gracias")
    assert out.reply == with_suggestion(expected)
    assert (out.node, out.llm_generated) == (name, True)
    assert h.llm.purposes() == ["intent", name, "auditor"]
    # The auditor judged the specialist's draft only, not the deterministic line.
    auditor_call = h.llm.calls[-1]
    assert "/bitacora" not in prompt_of(auditor_call)
    assert nothing_chronicled(h)
    assert h.state_of(user_id) == ConversationState.ACTIVE


def test_open_topic_gets_no_suggestion(make):
    h = make({"intent": [intent("personal")], "personal": [case_b()], "auditor": [approved()]})
    assert h.turn(h.user(), "discutí con mi hermano").reply == CASE_B_REPLY


def test_closed_topic_with_degraded_audit_still_gets_the_suggestion(make):
    def down(_messages):
        raise LLMError("provider down")

    h = make(
        {"intent": [intent("personal", topic_closed=True)], "personal": [case_b()], "auditor": down}
    )
    assert h.turn(h.user(), "ya está").reply == with_suggestion(CASE_B_REPLY)


def test_closed_topic_with_exhausted_audit_gets_only_the_fallback(make):
    h = make(
        {
            "intent": [intent("personal", topic_closed=True)],
            "personal": [case_b(), case_b(), case_b()],
            "auditor": [rejected("tono"), rejected("tono"), rejected("tono")],
        }
    )
    h_user = h.user()
    assert h.turn(h_user, "ya está").reply == AUDIT_FALLBACK_REPLY
    assert nothing_chronicled(h)


def test_closed_topic_on_a_deterministic_reply_gets_no_suggestion(make):
    h = make({"intent": [intent("memoria", topic_closed=True)], "memoria": [profile_update()]})
    assert h.turn(h.user(), "ya cerré ese tema").reply == NO_PROFILE_CHANGES_REPLY
    assert nothing_chronicled(h)


HEADERS = {"X-Webhook-Secret": TEST_SECRET}


def test_suggestion_is_never_replayed_through_history(settings):
    llm = FakeLLM(
        {
            "intent": [
                json.dumps({"intent": "personal", "confidence": 0.9, "topic_closed": True}),
                json.dumps({"intent": "laboral", "confidence": 0.9, "topic_closed": False}),
            ],
            "personal": [case_b()],
            "laboral": [case_a(frentes_referenciados=[])],
            "auditor": lambda _messages: approved(),
        }
    )
    notifier = RecordingNotifier()
    app = create_app(settings, llm=llm, notifier=notifier, checkpointer="memory")
    with Session(app.state.container.engine) as session:
        user = UserDirectory(session).create_for_chat(ALLOWED_CHAT, timezone="Europe/Madrid")
        TenantRepository(session, user.id).set_state(ConversationState.ACTIVE)
    client = TestClient(app)
    for update_id, text in ((1, "ya está, gracias"), (2, "¿Acepto otro cliente?")):
        payload = {"update_id": update_id, "chat_id": ALLOWED_CHAT, "text": text}
        client.post("/webhook/telegram", json=payload, headers=HEADERS)
    assert notifier.sent[0].text == with_suggestion(CASE_B_REPLY)
    laboral = next(c for c in llm.calls if c.purpose == "laboral")
    replayed = [m.content for m in laboral.messages if m.role == "assistant"]
    assert replayed == [CASE_B_REPLY]
    assert "/bitacora" not in prompt_of(laboral)

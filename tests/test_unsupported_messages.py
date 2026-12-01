"""S5: a Telegram message that is neither text nor voice gets a short deterministic reply."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from personal_sparring.api.app import create_app
from personal_sparring.domain.models import ConversationLog, InboundEvent, User
from personal_sparring.graph.replies import UNSUPPORTED_MESSAGE_REPLY
from personal_sparring.llm.base import FakeLLM
from personal_sparring.notifier import RecordingNotifier
from tests.conftest import ALLOWED_CHAT, TEST_SECRET

HEADERS = {"X-Webhook-Secret": TEST_SECRET}


def unsupported(update_id: int = 50, chat_id: int = ALLOWED_CHAT) -> dict:
    return {"update_id": update_id, "chat_id": chat_id, "message_id": 9}


@pytest.fixture
def notifier() -> RecordingNotifier:
    return RecordingNotifier()


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM({})  # any LLM call would fail the test


@pytest.fixture
def app(settings, llm, notifier):
    return create_app(settings, llm=llm, notifier=notifier, checkpointer="memory")


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


def test_unsupported_message_gets_the_deterministic_reply(app, client, llm, notifier):
    response = client.post("/webhook/unsupported", json=unsupported(), headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"status": "accepted"}
    assert UNSUPPORTED_MESSAGE_REPLY == "Por ahora entiendo mensajes de texto y notas de voz."
    assert [(m.chat_id, m.text, m.kind, m.idempotency_key) for m in notifier.sent] == [
        (ALLOWED_CHAT, UNSUPPORTED_MESSAGE_REPLY, "reply", "reply:50")
    ]
    assert llm.calls == []
    with Session(app.state.container.engine) as session:
        assert session.exec(select(ConversationLog)).all() == []
        assert session.exec(select(User)).all() == []
        event = session.get(InboundEvent, 50)
    assert (event.chat_id, event.kind) == (ALLOWED_CHAT, "unsupported")


def test_unsupported_endpoint_requires_the_webhook_secret(client, notifier):
    assert client.post("/webhook/unsupported", json=unsupported()).status_code == 401
    assert notifier.sent == []


def test_unsupported_endpoint_rejects_non_whitelisted_chats(client, notifier):
    response = client.post(
        "/webhook/unsupported", json=unsupported(chat_id=424242), headers=HEADERS
    )
    assert response.status_code == 403
    assert notifier.sent == []


def test_unsupported_replay_is_answered_once(client, notifier):
    first = client.post("/webhook/unsupported", json=unsupported(), headers=HEADERS)
    second = client.post("/webhook/unsupported", json=unsupported(), headers=HEADERS)
    assert (first.json(), second.json()) == ({"status": "accepted"}, {"status": "duplicate"})
    assert len(notifier.sent) == 1


def test_unsupported_shares_update_dedupe_with_text_messages(client, notifier):
    text = {"update_id": 51, "chat_id": ALLOWED_CHAT, "text": "/ayuda"}
    assert client.post("/webhook/telegram", json=text, headers=HEADERS).json() == {
        "status": "accepted"
    }
    response = client.post("/webhook/unsupported", json=unsupported(51), headers=HEADERS)
    assert response.json() == {"status": "duplicate"}
    assert len(notifier.sent) == 1


def test_unsupported_invalid_payload_is_rejected_generically(client):
    response = client.post(
        "/webhook/unsupported", json={"update_id": "x", "chat_id": ALLOWED_CHAT}, headers=HEADERS
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid payload"}

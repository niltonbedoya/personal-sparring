"""Walking skeleton: async webhooks -> graph -> outbound reply via n8n."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from personal_sparring.api.app import create_app
from personal_sparring.domain.models import ConversationLog, ConversationState, User
from personal_sparring.llm.base import FakeLLM, LLMError, OfflineLLM
from personal_sparring.notifier import RecordingNotifier
from tests.conftest import ALLOWED_CHAT, TEST_SECRET

HEADERS = {"X-Webhook-Secret": TEST_SECRET}


def message(update_id: int = 1, text: str = "Hola", chat_id: int = ALLOWED_CHAT) -> dict:
    return {"update_id": update_id, "chat_id": chat_id, "text": text, "from_name": "Tester"}


@pytest.fixture
def notifier() -> RecordingNotifier:
    return RecordingNotifier()


@pytest.fixture
def llm() -> FakeLLM:
    return FakeLLM({"personal": lambda msgs: "Respuesta de prueba"})


@pytest.fixture
def app(settings, llm, notifier):
    return create_app(settings, llm=llm, notifier=notifier, checkpointer="memory")


@pytest.fixture
def client(app) -> TestClient:
    return TestClient(app)


def db_session(app) -> Session:
    return Session(app.state.container.engine)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_message_is_accepted_and_reply_is_sent_via_notifier(client, notifier):
    response = client.post("/webhook/telegram", json=message(), headers=HEADERS)
    assert response.status_code == 200
    assert response.json() == {"status": "accepted"}
    assert len(notifier.sent) == 1
    sent = notifier.sent[0]
    assert sent.chat_id == ALLOWED_CHAT
    assert sent.text == "Respuesta de prueba"
    assert sent.kind == "reply"
    assert sent.idempotency_key == "reply:1"


def test_first_message_creates_user_in_onboarding_and_logs_both_turns(app, client):
    client.post("/webhook/telegram", json=message(), headers=HEADERS)
    with db_session(app) as session:
        user = session.exec(select(User).where(User.telegram_chat_id == ALLOWED_CHAT)).one()
        logs = session.exec(select(ConversationLog).where(ConversationLog.user_id == user.id)).all()
    assert user.state == ConversationState.ONBOARDING
    assert user.display_name == "Tester"
    assert [(log.role, log.content) for log in logs] == [
        ("user", "Hola"),
        ("assistant", "Respuesta de prueba"),
    ]


def test_missing_secret_is_rejected_without_processing(client, notifier):
    response = client.post("/webhook/telegram", json=message())
    assert response.status_code == 401
    assert notifier.sent == []


def test_non_whitelisted_chat_is_forbidden_and_not_stored(app, client, notifier):
    response = client.post("/webhook/telegram", json=message(chat_id=424242), headers=HEADERS)
    assert response.status_code == 403
    assert notifier.sent == []
    with db_session(app) as session:
        assert session.exec(select(User)).all() == []


def test_duplicate_update_is_processed_once(client, llm, notifier):
    first = client.post("/webhook/telegram", json=message(update_id=7), headers=HEADERS)
    second = client.post("/webhook/telegram", json=message(update_id=7), headers=HEADERS)
    assert first.json() == {"status": "accepted"}
    assert second.json() == {"status": "duplicate"}
    assert len(llm.calls) == 1
    assert len(notifier.sent) == 1


def test_invalid_payload_gets_generic_error_without_echo(client):
    response = client.post(
        "/webhook/telegram",
        json={"update_id": "x", "chat_id": ALLOWED_CHAT, "text": "my private secret text"},
        headers=HEADERS,
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "invalid payload"}
    assert "private secret" not in response.text


def test_overlong_text_is_rejected(client):
    response = client.post("/webhook/telegram", json=message(text="a" * 5000), headers=HEADERS)
    assert response.status_code == 422


def test_offline_llm_replies_with_configuration_notice(settings, notifier):
    client = TestClient(
        create_app(settings, llm=OfflineLLM(), notifier=notifier, checkpointer="memory")
    )
    client.post("/webhook/telegram", json=message(), headers=HEADERS)
    assert "no está configurado" in notifier.sent[0].text


def test_llm_failure_replies_with_safe_fallback(settings, notifier):
    def boom(_msgs):
        raise LLMError("provider down")

    client = TestClient(
        create_app(
            settings, llm=FakeLLM({"personal": boom}), notifier=notifier, checkpointer="memory"
        )
    )
    response = client.post("/webhook/telegram", json=message(), headers=HEADERS)
    assert response.status_code == 200
    assert "No he podido procesar" in notifier.sent[0].text
    assert "provider down" not in notifier.sent[0].text


def test_delivery_failure_does_not_break_the_webhook(settings, llm):
    failing = RecordingNotifier(fail_times=5)
    client = TestClient(create_app(settings, llm=llm, notifier=failing, checkpointer="memory"))
    response = client.post("/webhook/telegram", json=message(), headers=HEADERS)
    assert response.status_code == 200
    assert failing.attempts >= 1


def test_callback_endpoint_is_protected_and_accepted(client, notifier):
    payload = {
        "update_id": 99,
        "chat_id": ALLOWED_CHAT,
        "callback_id": "cb-1",
        "data": "unknown:action",
    }
    assert client.post("/webhook/callback", json=payload).status_code == 401
    response = client.post("/webhook/callback", json=payload, headers=HEADERS)
    assert response.json() == {"status": "accepted"}
    assert notifier.sent[-1].idempotency_key == "reply:99"


def test_storage_failure_during_turn_sends_fallback_and_never_logs_text(
    settings, llm, notifier, monkeypatch, caplog
):
    from sqlalchemy.exc import OperationalError

    from personal_sparring.graph.builder import FALLBACK_REPLY
    from personal_sparring.persistence.repositories import TenantRepository

    original = TenantRepository.add_log

    def failing_add_log(self, role, content, **kwargs):
        if role == "assistant":
            raise OperationalError("INSERT ...", ("secret text",), Exception("locked"))
        return original(self, role, content, **kwargs)

    monkeypatch.setattr(TenantRepository, "add_log", failing_add_log)
    client = TestClient(
        create_app(settings, llm=llm, notifier=notifier, checkpointer="memory"),
        raise_server_exceptions=True,
    )
    response = client.post("/webhook/telegram", json=message(), headers=HEADERS)
    assert response.status_code == 200
    assert notifier.sent[-1].text == FALLBACK_REPLY
    assert "secret text" not in caplog.text


def test_webhook_schedules_processing_instead_of_running_inline(app, notifier, monkeypatch):
    scheduled = []

    def record(self, func, *args, **kwargs):
        scheduled.append(func.__name__)

    monkeypatch.setattr("fastapi.BackgroundTasks.add_task", record)
    response = TestClient(app).post("/webhook/telegram", json=message(), headers=HEADERS)
    assert response.json() == {"status": "accepted"}
    assert scheduled == ["handle_message"]
    assert notifier.sent == []


def test_engine_hides_sql_parameters(app):
    assert app.state.container.engine.hide_parameters is True


def test_checkpoints_do_not_accumulate_across_turns(app, client):
    from personal_sparring.persistence.repositories import UserDirectory

    client.post("/webhook/telegram", json=message(update_id=1), headers=HEADERS)
    with db_session(app) as session:
        user_id = UserDirectory(session).get_by_chat_id(ALLOWED_CHAT).id
    saver = app.state.container.runner.graph.checkpointer
    config = {"configurable": {"thread_id": user_id}}
    after_one = len(list(saver.list(config)))
    client.post("/webhook/telegram", json=message(update_id=2, text="otra"), headers=HEADERS)
    client.post("/webhook/telegram", json=message(update_id=3, text="más"), headers=HEADERS)
    assert len(list(saver.list(config))) == after_one


def test_callback_data_limit_is_64_bytes_not_characters(client):
    payload = {"update_id": 5, "chat_id": ALLOWED_CHAT, "callback_id": "c", "data": "ñ" * 40}
    assert client.post("/webhook/callback", json=payload, headers=HEADERS).status_code == 422

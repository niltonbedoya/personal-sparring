"""S3: replies to voice notes are also sent as audio (local TTS); text replies stay text.

The audio travels to n8n as an optional base64 MP3 in the outbound payload, next to the
full text (always sent). Synthesis failures fall back to text-only, never silently.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from personal_sparring.api.app import create_app
from personal_sparring.domain.models import ConversationState
from personal_sparring.graph.replies import UNSUPPORTED_MESSAGE_REPLY, VOICE_NOT_UNDERSTOOD_REPLY
from personal_sparring.llm.base import FakeLLM
from personal_sparring.notifier import N8nNotifier, OutboundMessage, RecordingNotifier
from personal_sparring.observability.logging import JsonFormatter
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from personal_sparring.stt.base import FakeTranscriber
from personal_sparring.tts.base import (
    FakeSynthesizer,
    SynthesisError,
    SynthesisUnavailableError,
)
from personal_sparring.tts.text import TRUNCATION_NOTE
from tests.conftest import ALLOWED_CHAT, TEST_SECRET
from tests.graph_support import ListHandler, events

HEADERS = {"X-Webhook-Secret": TEST_SECRET}
GENERAL_INTENT = '{"intent": "general", "confidence": 0.9, "topic_closed": false}'
APPROVED_VERDICT = '{"verdict": "APPROVED", "reasons": []}'
TRANSCRIPT = "¿Qué hago con el proyecto nuevo?"
REPLY = "Respuesta de prueba"
TEXT_PAYLOAD_KEYS = {"chat_id", "text", "kind", "idempotency_key", "buttons", "input_mode"}


def voice_fields(update_id: int = 1) -> dict:
    return {
        "update_id": str(update_id),
        "chat_id": str(ALLOWED_CHAT),
        "message_id": "77",
        "date": "1764590000",
        "duration": "12",
        "mime_type": "audio/ogg",
        "from_name": "Tester",
    }


def post_voice(client, update_id: int = 1):
    return client.post(
        "/webhook/voice",
        data=voice_fields(update_id),
        files={"audio": ("voice.ogg", b"OggS-synthetic", "audio/ogg")},
        headers=HEADERS,
    )


def post_text(client, update_id: int = 5, text: str = "Hola"):
    payload = {"update_id": update_id, "chat_id": ALLOWED_CHAT, "text": text}
    return client.post("/webhook/telegram", json=payload, headers=HEADERS)


def activate(app) -> None:
    with Session(app.state.container.engine) as session:
        user = UserDirectory(session).create_for_chat(ALLOWED_CHAT, timezone="Europe/Madrid")
        TenantRepository(session, user.id).set_state(ConversationState.ACTIVE)


def llm_replying(reply: str = REPLY) -> FakeLLM:
    return FakeLLM(
        {
            "intent": lambda msgs: GENERAL_INTENT,
            "personal": lambda msgs: reply,
            "auditor": lambda msgs: APPROVED_VERDICT,
        }
    )


def build(settings, *, synthesizer=None, llm=None, notifier=None, transcriber=None):
    app = create_app(
        settings,
        llm=llm or llm_replying(),
        notifier=notifier,
        checkpointer="memory",
        transcriber=transcriber or FakeTranscriber(transcript=TRANSCRIPT),
        synthesizer=synthesizer,
    )
    activate(app)
    return app


@pytest.fixture
def notifier() -> RecordingNotifier:
    return RecordingNotifier()


@pytest.fixture
def synthesizer() -> FakeSynthesizer:
    return FakeSynthesizer()


@pytest.fixture
def service_logs():
    logger = logging.getLogger("personal_sparring.service")
    handler = ListHandler()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler.records
    logger.removeHandler(handler)
    logger.setLevel(previous)


def tts_record(records) -> logging.LogRecord:
    matches = [r for r in records if getattr(r, "event", None) == "tts.synthesis"]
    assert len(matches) == 1
    return matches[0]


def decoded_audio(message: OutboundMessage) -> bytes:
    assert message.audio_base64 is not None
    return base64.b64decode(message.audio_base64)


# ----------------------------------------------------------------- happy path
def test_voice_reply_carries_the_spoken_reply_as_mp3_and_the_full_text(
    settings, notifier, synthesizer, service_logs
):
    app = build(settings, synthesizer=synthesizer, notifier=notifier)
    assert post_voice(TestClient(app)).json() == {"status": "accepted"}
    [message] = notifier.sent
    assert synthesizer.texts == [REPLY + "."]
    assert decoded_audio(message) == b"FAKE-MP3:" + (REPLY + ".").encode()
    assert (message.audio_mime, message.audio_filename) == ("audio/mpeg", "respuesta.mp3")
    # The text is still sent in full, with the echo; only the audio skips the echo.
    assert message.text == f"🎙️ Te entendí: «{TRANSCRIPT}»\n\n{REPLY}"
    assert (message.input_mode, message.kind, message.idempotency_key) == (
        "voice",
        "reply",
        "reply:1",
    )
    record = tts_record(service_logs)
    assert record.levelno == logging.INFO
    assert record.fields == {
        "reply_chars": len(REPLY),
        "spoken_chars": len(REPLY) + 1,
        "truncated": False,
        "synthesis_seconds": record.fields["synthesis_seconds"],
        "bytes": len(b"FAKE-MP3:" + (REPLY + ".").encode()),
        "outcome": "ok",
    }
    assert isinstance(record.fields["synthesis_seconds"], float)


def test_spoken_text_is_cleaned_of_emojis_and_markdown(settings, notifier, synthesizer):
    reply = "## Destilado 🧊\n- **Uno**: hecho ✅\n- Dos [ver](https://example.test)"
    app = build(settings, synthesizer=synthesizer, notifier=notifier, llm=llm_replying(reply))
    post_voice(TestClient(app))
    assert synthesizer.texts == ["Destilado. Uno: hecho. Dos ver."]
    assert notifier.sent[0].text.endswith(reply)


def test_echo_and_private_text_never_reach_the_logs(settings, notifier, synthesizer, service_logs):
    app = build(settings, synthesizer=synthesizer, notifier=notifier)
    post_voice(TestClient(app))
    assert all("Te entendí" not in text for text in synthesizer.texts)
    formatter = JsonFormatter()
    output = "\n".join(formatter.format(r) for r in service_logs)
    assert REPLY not in output and TRANSCRIPT not in output and "FAKE-MP3" not in output


def test_long_reply_is_spoken_up_to_a_sentence_and_sent_in_full(
    settings, notifier, synthesizer, service_logs
):
    reply = "Primera idea clara. " + "Otra frase de relleno para alargar. " * 80
    capped = settings.model_copy(update={"tts_max_chars": 300})
    app = build(capped, synthesizer=synthesizer, notifier=notifier, llm=llm_replying(reply))
    post_voice(TestClient(app))
    [spoken] = synthesizer.texts
    assert len(spoken) <= 300 and spoken.endswith(TRUNCATION_NOTE)
    assert notifier.sent[0].text.endswith(reply)  # full text below the audio
    assert tts_record(service_logs).fields["truncated"] is True


# --------------------------------------------------------- previous behaviour
def test_text_messages_keep_text_only_replies(settings, notifier, synthesizer, service_logs):
    app = build(settings, synthesizer=synthesizer, notifier=notifier)
    post_text(TestClient(app))
    [message] = notifier.sent
    assert (message.text, message.input_mode) == (REPLY, "text")
    assert (message.audio_base64, message.audio_mime, message.audio_filename) == (None,) * 3
    assert synthesizer.texts == []
    assert events(service_logs, "tts.synthesis") == []


def test_unsupported_messages_keep_the_text_only_reply(settings, notifier, synthesizer):
    app = build(settings, synthesizer=synthesizer, notifier=notifier, llm=FakeLLM({}))
    payload = {"update_id": 50, "chat_id": ALLOWED_CHAT, "message_id": 9}
    TestClient(app).post("/webhook/unsupported", json=payload, headers=HEADERS)
    assert [(m.text, m.audio_base64) for m in notifier.sent] == [(UNSUPPORTED_MESSAGE_REPLY, None)]
    assert synthesizer.texts == []


def test_voice_error_replies_stay_text_only(settings, notifier, synthesizer):
    """Decision: fixed voice notices (not understood, too long, busy) are not synthesized."""
    app = build(
        settings, synthesizer=synthesizer, notifier=notifier, transcriber=FakeTranscriber("")
    )
    post_voice(TestClient(app))
    assert [(m.text, m.input_mode, m.audio_base64) for m in notifier.sent] == [
        (VOICE_NOT_UNDERSTOOD_REPLY, "voice", None)
    ]
    assert synthesizer.texts == []


# ------------------------------------------------------------------ failures
@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (SynthesisError("synthesis failed (RuntimeError)"), "failed"),
        (SynthesisUnavailableError("piper voice files not found"), "unavailable"),
        (MemoryError(), "failed"),
    ],
)
def test_synthesis_failure_falls_back_to_text_and_is_logged(
    settings, notifier, service_logs, error, outcome
):
    app = build(settings, synthesizer=FakeSynthesizer(error=error), notifier=notifier)
    post_voice(TestClient(app))
    [message] = notifier.sent
    assert message.text == f"🎙️ Te entendí: «{TRANSCRIPT}»\n\n{REPLY}"
    assert message.audio_base64 is None
    record = tts_record(service_logs)
    assert record.levelno == logging.WARNING
    assert record.fields["outcome"] == outcome
    assert record.fields["bytes"] == 0


def test_synthesis_timeout_falls_back_to_text(settings, notifier, service_logs):
    quick = settings.model_copy(update={"tts_timeout_seconds": 0.05})
    slow = FakeSynthesizer(delay=2.0)
    app = build(quick, synthesizer=slow, notifier=notifier)
    started = time.perf_counter()
    post_voice(TestClient(app))
    assert time.perf_counter() - started < 1.5
    assert [m.audio_base64 for m in notifier.sent] == [None]
    assert notifier.sent[0].text.endswith(REPLY)
    record = tts_record(service_logs)
    assert (record.levelno, record.fields["outcome"]) == (logging.WARNING, "timeout")


def test_tts_provider_none_answers_voice_with_text_only(settings, notifier, service_logs):
    disabled = settings.model_copy(update={"tts_provider": "none"})
    app = build(disabled, notifier=notifier)
    post_voice(TestClient(app))
    assert [m.audio_base64 for m in notifier.sent] == [None]
    record = tts_record(service_logs)
    assert (record.levelno, record.fields["outcome"]) == (logging.INFO, "disabled")


def test_reply_with_nothing_speakable_is_sent_without_audio(settings, notifier, service_logs):
    synthesizer = FakeSynthesizer()
    app = build(settings, synthesizer=synthesizer, notifier=notifier, llm=llm_replying("👍🎉"))
    post_voice(TestClient(app))
    assert [m.audio_base64 for m in notifier.sent] == [None]
    assert synthesizer.texts == []
    assert tts_record(service_logs).fields["outcome"] == "empty"


def test_fake_tts_provider_from_settings_is_wired(settings, notifier):
    assert settings.tts_provider == "fake"
    app = build(settings, notifier=notifier)
    post_voice(TestClient(app))
    assert decoded_audio(notifier.sent[0]).startswith(b"FAKE-MP3:")


def test_voice_warms_up_at_startup_without_blocking_health(settings, notifier):
    release = threading.Event()

    class SlowWarmUp(FakeSynthesizer):
        warmed = False

        def warm_up(self):
            def load():
                release.wait(timeout=5)
                SlowWarmUp.warmed = True

            thread = threading.Thread(target=load, daemon=True)
            thread.start()
            return thread

    app = build(settings, synthesizer=SlowWarmUp(), notifier=notifier)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert SlowWarmUp.warmed is False
        release.set()
        deadline = time.monotonic() + 5
        while not SlowWarmUp.warmed and time.monotonic() < deadline:
            time.sleep(0.01)
    assert SlowWarmUp.warmed is True


# ---------------------------------------------------------- outbound payload
def capture_payload(message: OutboundMessage) -> dict:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(200)

    N8nNotifier(
        url="http://n8n.test/webhook/outbound",
        secret="outbound-secret-0123456789",
        timeout=5,
        transport=httpx.MockTransport(handler),
        retry_delays=(),
    ).send(message)
    return seen["body"]


def test_text_payload_to_n8n_is_unchanged():
    message = OutboundMessage(chat_id=1, text="Hola", idempotency_key="reply:1")
    body = capture_payload(message)
    assert set(body) == TEXT_PAYLOAD_KEYS
    assert body == {
        "chat_id": 1,
        "text": "Hola",
        "kind": "reply",
        "idempotency_key": "reply:1",
        "buttons": None,
        "input_mode": "text",
    }


def test_voice_payload_to_n8n_adds_the_base64_mp3():
    audio = base64.b64encode(b"\xff\xfbMP3").decode()
    message = OutboundMessage(
        chat_id=1, text="Hola", idempotency_key="reply:1", input_mode="voice", audio_base64=audio
    )
    body = capture_payload(message)
    assert set(body) == TEXT_PAYLOAD_KEYS | {"audio_base64", "audio_mime", "audio_filename"}
    assert (body["audio_base64"], body["audio_mime"], body["audio_filename"]) == (
        audio,
        "audio/mpeg",
        "respuesta.mp3",
    )


def test_audio_metadata_without_audio_is_dropped():
    message = OutboundMessage(
        chat_id=1, text="x", idempotency_key="k", audio_mime="audio/mpeg", audio_filename="a.mp3"
    )
    assert (message.audio_mime, message.audio_filename) == (None, None)


def test_voice_turn_after_a_stalled_synthesis_skips_audio_without_waiting(
    settings, notifier, service_logs
):
    # The timeout is long enough that a turn waiting on it is clearly distinguishable from
    # one that skips audio at once, even on a slow CI runner.
    quick = settings.model_copy(update={"tts_timeout_seconds": 1.0})
    slow = FakeSynthesizer(delay=3.0)
    app = build(quick, synthesizer=slow, notifier=notifier)
    client = TestClient(app)
    post_voice(client, update_id=1)
    started = time.perf_counter()
    post_voice(client, update_id=2)
    assert time.perf_counter() - started < 0.6
    assert [m.audio_base64 for m in notifier.sent] == [None, None]
    assert len(slow.texts) == 1
    outcomes = [r.fields["outcome"] for r in service_logs if r.getMessage() == "tts.synthesis"]
    assert outcomes == ["timeout", "busy"]
    record = [r for r in service_logs if r.getMessage() == "tts.synthesis"][-1]
    assert record.levelno == logging.WARNING


def test_synthesizer_raising_base_exception_falls_back_to_text(settings, notifier, service_logs):
    class Interrupting:
        def synthesize(self, text: str) -> bytes:
            raise KeyboardInterrupt

    app = build(settings, synthesizer=Interrupting(), notifier=notifier)
    post_voice(TestClient(app))
    assert [m.audio_base64 for m in notifier.sent] == [None]
    assert notifier.sent[0].text.endswith(REPLY)
    assert tts_record(service_logs).fields["outcome"] == "failed"

"""Spoken replies as Telegram voice notes (sendVoice, OGG/Opus).

n8n's Telegram node has no sendVoice, and an audio file joins the client's music playlist
(it auto-plays older audios when one ends). When TELEGRAM_BOT_TOKEN is set the API sends
the voice note itself; the text still goes through n8n. Without it, nothing changes.
"""

from __future__ import annotations

import io
import json
import logging

import av
import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from personal_sparring.api.app import build_voice_sender, create_app
from personal_sparring.notifier import RecordingNotifier
from personal_sparring.stt.base import FakeTranscriber
from personal_sparring.tts.base import FakeSynthesizer, SynthesisError
from personal_sparring.tts.factory import build_synthesizer
from personal_sparring.tts.piper_client import PiperSynthesizer, wav_to_ogg_opus
from personal_sparring.voice_sender import (
    RecordingVoiceSender,
    TelegramVoiceSender,
    VoiceSendError,
)
from tests.test_tts_port import FakePiperVoice, sine_wav, voice_files
from tests.test_voice_reply import (
    REPLY,
    TRANSCRIPT,
    activate,
    llm_replying,
    post_text,
    post_voice,
)

TOKEN = "123456:TEST-token_abc"


def ogg_info(data: bytes) -> tuple[str, int, float]:
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.audio[0]
        duration = float(container.duration or 0) / 1_000_000
        return stream.codec_context.name, stream.rate, duration


# ------------------------------------------------------------------ settings
def test_bot_token_is_optional_and_never_shown(settings):
    assert settings.telegram_bot_token is None
    configured = settings.model_copy(update={"telegram_bot_token": SecretStr(TOKEN)})
    assert TOKEN not in repr(configured)


# ------------------------------------------------------------------ encoding
def test_wav_is_encoded_as_ogg_opus_voice_audio():
    data = wav_to_ogg_opus(sine_wav(seconds=1.0))
    assert data[:4] == b"OggS"
    codec, rate, duration = ogg_info(data)
    assert (codec, rate) == ("opus", 48000)
    assert duration == pytest.approx(1.0, abs=0.1)


def test_invalid_wav_is_a_synthesis_error_for_ogg_too():
    with pytest.raises(SynthesisError):
        wav_to_ogg_opus(b"not a wav at all")


def test_piper_can_produce_ogg_opus(tmp_path):
    voice = FakePiperVoice()
    piper = PiperSynthesizer(
        voice_name="es_ES-davefx-medium",
        voice_dir=str(voice_files(tmp_path)),
        audio_format="ogg_opus",
        voice_loader=lambda path: voice,
    )
    assert piper.synthesize("Hola")[:4] == b"OggS"


def test_factory_uses_ogg_opus_only_when_the_bot_sends_voice_notes(settings, tmp_path):
    piper = settings.model_copy(update={"tts_provider": "piper", "piper_voice_dir": str(tmp_path)})
    assert build_synthesizer(piper).audio_format == "mp3"
    with_token = piper.model_copy(update={"telegram_bot_token": SecretStr(TOKEN)})
    assert build_synthesizer(with_token).audio_format == "ogg_opus"


# ------------------------------------------------------------ Telegram adapter
def telegram(handler) -> TelegramVoiceSender:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return TelegramVoiceSender(token=TOKEN, client=client)


def test_sender_posts_the_voice_note_to_send_voice():
    seen: list[httpx.Request] = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 7}})

    telegram(handler).send_voice(chat_id=4242, audio=b"OggS-audio")
    [request] = seen
    assert request.method == "POST"
    assert str(request.url) == f"https://api.telegram.org/bot{TOKEN}/sendVoice"
    body = request.read()
    assert b'name="chat_id"\r\n\r\n4242' in body
    assert b'name="voice"; filename="respuesta.ogg"' in body
    assert b"Content-Type: audio/ogg" in body
    assert b"OggS-audio" in body


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(400, json={"ok": False, "description": "Bad Request: chat not found"}),
        httpx.Response(200, json={"ok": False}),
        httpx.Response(502, text="bad gateway"),
    ],
)
def test_sender_reports_telegram_failures_without_the_token(response):
    with pytest.raises(VoiceSendError) as info:
        telegram(lambda request: response).send_voice(chat_id=1, audio=b"x")
    assert TOKEN not in str(info.value)
    assert "123456" not in str(info.value)


def test_sender_reports_network_errors_without_the_token():
    def handler(request):
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    with pytest.raises(VoiceSendError) as info:
        telegram(handler).send_voice(chat_id=1, audio=b"x")
    assert TOKEN not in str(info.value)


def test_voice_sender_is_built_only_with_a_token(settings):
    assert build_voice_sender(settings) is None
    sender = build_voice_sender(
        settings.model_copy(update={"telegram_bot_token": SecretStr(TOKEN)})
    )
    assert isinstance(sender, TelegramVoiceSender)


# ------------------------------------------------------------- conversation
@pytest.fixture
def api_logs():
    logger = logging.getLogger("personal_sparring.service")
    records: list[logging.LogRecord] = []

    class Collect(logging.Handler):
        def emit(self, record):
            records.append(record)

    handler = Collect()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield records
    logger.removeHandler(handler)
    logger.setLevel(previous)


def build_app(settings, *, voice_sender, notifier, synthesizer=None):
    app = create_app(
        settings,
        llm=llm_replying(),
        notifier=notifier,
        checkpointer="memory",
        transcriber=FakeTranscriber(transcript=TRANSCRIPT),
        synthesizer=synthesizer or FakeSynthesizer(),
        voice_sender=voice_sender,
    )
    activate(app)
    return app


def delivery_events(records) -> list[logging.LogRecord]:
    return [r for r in records if getattr(r, "event", None) == "voice.delivery"]


def test_voice_turn_sends_a_voice_note_then_the_text_without_audio(settings, api_logs):
    order: list[str] = []
    sender = RecordingVoiceSender(on_send=lambda: order.append("voice"))
    notifier = RecordingNotifier()
    original_send = notifier.send

    def send(message):
        order.append("text")
        original_send(message)

    notifier.send = send
    post_voice(TestClient(build_app(settings, voice_sender=sender, notifier=notifier)))

    assert order == ["voice", "text"]
    [(chat_id, audio)] = sender.sent
    assert chat_id == notifier.sent[0].chat_id
    assert audio.startswith(b"FAKE-MP3:" + REPLY.encode("utf-8"))
    [message] = notifier.sent
    assert message.audio_base64 is None
    assert "audio_base64" not in message.payload()
    assert message.text.endswith(REPLY)
    [event] = delivery_events(api_logs)
    assert (event.levelno, event.fields["outcome"]) == (logging.INFO, "ok")
    assert event.fields["bytes"] == len(audio)


def test_failed_voice_note_still_sends_the_text_and_logs_without_the_token(settings, api_logs):
    sender = RecordingVoiceSender(error=VoiceSendError("telegram sendVoice failed (400)"))
    notifier = RecordingNotifier()
    post_voice(TestClient(build_app(settings, voice_sender=sender, notifier=notifier)))

    [message] = notifier.sent
    assert message.text.endswith(REPLY)
    assert message.audio_base64 is None
    [event] = delivery_events(api_logs)
    assert (event.levelno, event.fields["outcome"]) == (logging.WARNING, "failed")
    assert event.fields["error_type"] == "VoiceSendError"
    rendered = json.dumps([getattr(r, "fields", {}) for r in api_logs]) + " ".join(
        r.getMessage() for r in api_logs
    )
    assert TOKEN not in rendered


def test_text_turns_never_send_voice_notes(settings, api_logs):
    sender = RecordingVoiceSender()
    notifier = RecordingNotifier()
    post_text(TestClient(build_app(settings, voice_sender=sender, notifier=notifier)))
    assert sender.sent == []
    assert notifier.sent[0].audio_base64 is None
    assert delivery_events(api_logs) == []


def test_voice_turn_without_audio_sends_no_voice_note(settings, api_logs):
    disabled = settings.model_copy(update={"tts_provider": "none"})
    sender = RecordingVoiceSender()
    notifier = RecordingNotifier()
    app = create_app(
        disabled,
        llm=llm_replying(),
        notifier=notifier,
        checkpointer="memory",
        transcriber=FakeTranscriber(transcript=TRANSCRIPT),
        voice_sender=sender,
    )
    activate(app)
    post_voice(TestClient(app))
    assert sender.sent == []
    assert notifier.sent[0].text.endswith(REPLY)
    assert delivery_events(api_logs) == []


def test_http_client_logs_never_carry_the_token(caplog):
    # httpx logs each request line with its full URL, and the token is part of the URL path.
    from personal_sparring.observability.logging import configure_logging

    # Do not rely on a third-party import (e.g. LiteLLM) having silenced these loggers.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.NOTSET)
    configure_logging("DEBUG")
    with caplog.at_level(logging.DEBUG):
        telegram(lambda request: httpx.Response(200, json={"ok": True})).send_voice(1, b"x")
    rendered = " ".join(record.getMessage() for record in caplog.records)
    assert TOKEN not in rendered


def test_sender_uses_short_timeouts_so_the_text_is_not_held_back():
    sender = TelegramVoiceSender(token=TOKEN)
    assert sender.timeout == httpx.Timeout(15.0, connect=5.0)


def test_failed_voice_note_logs_the_telegram_status(settings, api_logs):
    sender = RecordingVoiceSender(error=VoiceSendError("telegram sendVoice failed (HTTP 401)"))
    notifier = RecordingNotifier()
    post_voice(TestClient(build_app(settings, voice_sender=sender, notifier=notifier)))
    [event] = delivery_events(api_logs)
    assert event.fields["reason"] == "telegram sendVoice failed (HTTP 401)"


def test_unexpected_voice_errors_never_log_their_message(settings, api_logs):
    sender = RecordingVoiceSender(error=RuntimeError("private reply text"))
    notifier = RecordingNotifier()
    post_voice(TestClient(build_app(settings, voice_sender=sender, notifier=notifier)))
    [event] = delivery_events(api_logs)
    assert event.fields["error_type"] == "RuntimeError"
    assert event.fields["reason"] is None
    assert notifier.sent[0].text.endswith(REPLY)

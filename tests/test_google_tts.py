"""TTS_PROVIDER=google: Google Cloud Text-to-Speech adapter (S17). No network: every
request goes through an `httpx.MockTransport`."""

from __future__ import annotations

import base64
import json

import httpx
import pytest
from pydantic import ValidationError

from personal_sparring.config import Settings
from personal_sparring.tts.base import SynthesisError, SynthesisUnavailableError
from personal_sparring.tts.factory import build_synthesizer
from personal_sparring.tts.google_client import GOOGLE_TTS_URL, GoogleSynthesizer, language_of
from tests.conftest import TEST_SECRET

SECRET_TEXT = "TEXTO-PRIVADO-MARK"
API_KEY = "google-key-MARK"


def settings_for(**overrides) -> Settings:
    values = {"webhook_secret": TEST_SECRET, "allowed_chat_ids": "1"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def recording_client(status: int = 200, body: dict | None = None):
    requests: list[httpx.Request] = []
    audio = base64.b64encode(b"AUDIO-BYTES").decode()

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(status, json=body if body is not None else {"audioContent": audio})

    return httpx.Client(transport=httpx.MockTransport(handler)), requests


def synthesizer(client, **overrides) -> GoogleSynthesizer:
    values = {"api_key": API_KEY, "voice": "es-ES-Chirp3-HD-Aoede", "client": client}
    values.update(overrides)
    return GoogleSynthesizer(**values)


def test_language_code_comes_from_the_voice_name():
    assert language_of("es-ES-Chirp3-HD-Aoede") == "es-ES"
    assert language_of("es-US-Neural2-A") == "es-US"


def test_synthesis_posts_text_voice_and_mp3_encoding_with_the_key_in_a_header():
    client, requests = recording_client()
    audio = synthesizer(client).synthesize("Hola, ¿qué tal?")
    assert audio == b"AUDIO-BYTES"
    (request,) = requests
    assert str(request.url) == GOOGLE_TTS_URL  # the key never travels in the URL
    assert request.headers["X-Goog-Api-Key"] == API_KEY
    assert json.loads(request.content) == {
        "input": {"text": "Hola, ¿qué tal?"},
        "voice": {"languageCode": "es-ES", "name": "es-ES-Chirp3-HD-Aoede"},
        "audioConfig": {"audioEncoding": "MP3"},
    }


def test_voice_notes_ask_google_for_ogg_opus():
    client, requests = recording_client()
    synthesizer(client, audio_format="ogg_opus").synthesize("Hola")
    assert json.loads(requests[0].content)["audioConfig"] == {"audioEncoding": "OGG_OPUS"}


def test_missing_key_is_unavailable_without_any_request():
    client, requests = recording_client()
    with pytest.raises(SynthesisUnavailableError):
        synthesizer(client, api_key=None).synthesize(SECRET_TEXT)
    assert requests == []


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_credentials_are_unavailable(status):
    client, _ = recording_client(status=status, body={"error": SECRET_TEXT})
    with pytest.raises(SynthesisUnavailableError) as info:
        synthesizer(client).synthesize(SECRET_TEXT)
    assert str(status) in str(info.value)


@pytest.mark.parametrize(
    ("status", "body"),
    [(500, {"error": SECRET_TEXT}), (200, {"nope": 1}), (200, {"audioContent": "!!"})],
)
def test_failures_raise_without_echoing_the_text_or_the_key(status, body):
    client, _ = recording_client(status=status, body=body)
    with pytest.raises(SynthesisError) as info:
        synthesizer(client).synthesize(SECRET_TEXT)
    assert SECRET_TEXT not in str(info.value)
    assert API_KEY not in str(info.value)


def test_transport_errors_raise_synthesis_error():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(SynthesisError) as info:
        synthesizer(client).synthesize(SECRET_TEXT)
    assert "ConnectTimeout" in str(info.value)


def test_factory_builds_the_google_synthesizer_from_settings():
    built = build_synthesizer(
        settings_for(
            tts_provider="google", google_tts_api_key=API_KEY, google_tts_voice="es-US-Neural2-A"
        )
    )
    assert isinstance(built, GoogleSynthesizer)
    assert (built.voice, built.language, built.audio_format) == (
        "es-US-Neural2-A",
        "es-US",
        "mp3",
    )


def test_factory_uses_ogg_opus_when_replies_go_out_as_voice_notes():
    built = build_synthesizer(
        settings_for(
            tts_provider="google", google_tts_api_key=API_KEY, telegram_bot_token="123:abc"
        )
    )
    assert built.audio_format == "ogg_opus"


def test_default_voice_is_a_spanish_chirp3_hd_voice():
    assert settings_for().google_tts_voice == "es-ES-Chirp3-HD-Aoede"


@pytest.mark.parametrize("voice", ["", "Aoede", "es_ES-davefx-medium"])
def test_invalid_voice_names_are_rejected(voice):
    with pytest.raises(ValidationError):
        settings_for(google_tts_voice=voice)


def test_the_api_key_is_a_secret():
    settings = settings_for(google_tts_api_key=API_KEY)
    assert API_KEY not in repr(settings)

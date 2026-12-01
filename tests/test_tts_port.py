"""Text-to-speech port (S3): settings, factory, FakeSynthesizer, text cleaning and Piper.

The Piper adapter is exercised with an injected voice loader: the default suite never
loads a real voice. A real-voice smoke test runs only when the voice files are present.
"""

from __future__ import annotations

import io
import logging
import math
import os
import struct
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace

import av
import pytest
from pydantic import ValidationError

from personal_sparring.config import Settings
from personal_sparring.tts.base import (
    MP3_MIME_TYPE,
    FakeSynthesizer,
    SynthesisDisabledError,
    SynthesisError,
    SynthesisUnavailableError,
    UnavailableSynthesizer,
)
from personal_sparring.tts.factory import build_synthesizer
from personal_sparring.tts.piper_client import PiperSynthesizer, wav_to_mp3
from personal_sparring.tts.text import TRUNCATION_NOTE, clean_for_speech, speakable_text
from tests.conftest import TEST_SECRET


def settings_for(**overrides) -> Settings:
    values = {"webhook_secret": TEST_SECRET, "allowed_chat_ids": "1"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def sine_wav(seconds: float = 0.5, rate: int = 22050) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        frames = int(seconds * rate)
        wav.writeframes(
            b"".join(
                struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * i / rate)))
                for i in range(frames)
            )
        )
    return buffer.getvalue()


def mp3_duration(data: bytes) -> float:
    with av.open(io.BytesIO(data), format="mp3") as container:
        stream = container.streams.audio[0]
        assert stream.codec_context.name.startswith("mp3")
        samples = sum(frame.samples for frame in container.decode(audio=0))
        return samples / stream.rate


# ------------------------------------------------------------------ settings
def test_tts_settings_defaults():
    settings = settings_for()
    assert settings.tts_provider == "piper"
    assert settings.piper_voice == "es_ES-davefx-medium"
    assert settings.piper_voice_dir == "data/piper"
    assert settings.tts_max_chars == 1500
    assert settings.tts_timeout_seconds == 60


def test_tts_settings_read_from_environment(monkeypatch):
    monkeypatch.setenv("WEBHOOK_SECRET", TEST_SECRET)
    monkeypatch.setenv("ALLOWED_CHAT_IDS", "1")
    monkeypatch.setenv("TTS_PROVIDER", "none")
    monkeypatch.setenv("PIPER_VOICE", "es_ES-sharvard-medium")
    monkeypatch.setenv("PIPER_VOICE_DIR", "/opt/piper-voices")
    monkeypatch.setenv("TTS_MAX_CHARS", "800")
    monkeypatch.setenv("TTS_TIMEOUT_SECONDS", "15")
    settings = Settings(_env_file=None)
    assert (
        settings.tts_provider,
        settings.piper_voice,
        settings.piper_voice_dir,
        settings.tts_max_chars,
        settings.tts_timeout_seconds,
    ) == ("none", "es_ES-sharvard-medium", "/opt/piper-voices", 800, 15)


@pytest.mark.parametrize(
    "overrides",
    [
        {"tts_provider": "openai"},
        {"piper_voice": ""},
        {"piper_voice_dir": ""},
        {"tts_max_chars": 99},
        {"tts_timeout_seconds": 0},
        {"piper_speaker_id": -1},
    ],
)
def test_invalid_tts_settings_are_rejected(overrides):
    with pytest.raises(ValidationError):
        settings_for(**overrides)


# ------------------------------------------------------------------- factory
def test_factory_fake_provider_returns_fake_synthesizer():
    synthesizer = build_synthesizer(settings_for(tts_provider="fake"))
    assert isinstance(synthesizer, FakeSynthesizer)
    assert synthesizer.synthesize("Hola") == b"FAKE-MP3:Hola"


def test_factory_none_provider_reports_tts_disabled():
    synthesizer = build_synthesizer(settings_for(tts_provider="none"))
    assert isinstance(synthesizer, UnavailableSynthesizer)
    with pytest.raises(SynthesisDisabledError):
        synthesizer.synthesize("Hola")
    assert issubclass(SynthesisDisabledError, SynthesisUnavailableError)


def test_factory_default_builds_piper_lazily_from_settings(tmp_path):
    settings = settings_for(piper_voice="es_ES-x-low", piper_voice_dir=str(tmp_path))
    synthesizer = build_synthesizer(settings)
    assert isinstance(synthesizer, PiperSynthesizer)
    assert (synthesizer.voice_name, synthesizer.voice_dir) == ("es_ES-x-low", str(tmp_path))
    assert synthesizer.loaded is False  # nothing loaded at startup
    assert synthesizer.speaker_id is None  # single-speaker voices need no speaker


def test_factory_passes_the_configured_speaker_to_piper(tmp_path):
    settings = settings_for(piper_voice_dir=str(tmp_path), piper_speaker_id=1)
    assert build_synthesizer(settings).speaker_id == 1


# ---------------------------------------------------------- FakeSynthesizer
def test_fake_synthesizer_records_texts_and_can_fail_or_stall():
    fake = FakeSynthesizer()
    assert fake.synthesize("uno") == b"FAKE-MP3:uno"
    assert fake.texts == ["uno"]
    with pytest.raises(SynthesisError):
        FakeSynthesizer(error=SynthesisError("boom")).synthesize("x")
    started = time.perf_counter()
    FakeSynthesizer(delay=0.05).synthesize("x")
    assert time.perf_counter() - started >= 0.05
    assert MP3_MIME_TYPE == "audio/mpeg"


# ------------------------------------------------------------- text cleaning
def test_cleaning_strips_emojis_and_emoji_modifiers():
    assert clean_for_speech("Hola 👋🏽 equipo ✅ listo 🚀") == "Hola equipo listo."
    assert clean_for_speech("❤️ Bien 👨‍👩‍👧 hecho 🇪🇸") == "Bien hecho."


def test_cleaning_keeps_spanish_letters_and_punctuation():
    text = "¿Qué opinas, María? ¡Año difícil! 25° y 3,5 € «sí»."
    assert clean_for_speech(text) == text


def test_cleaning_removes_markdown_emphasis_and_headings():
    assert clean_for_speech("## Destilado en frío") == "Destilado en frío."
    assert clean_for_speech("Esto es **muy** importante y _urgente_ ~~no~~") == (
        "Esto es muy importante y urgente no."
    )
    assert clean_for_speech("Usa `uv sync` ahora") == "Usa uv sync ahora."


def test_cleaning_removes_bullet_markers_and_keeps_numbered_items():
    text = "Opciones:\n- primera\n* segunda\n• tercera\n1. Uno\n2) Dos"
    assert clean_for_speech(text) == ("Opciones: primera. segunda. tercera. 1. Uno. 2) Dos.")


def test_cleaning_drops_links_code_fences_and_quotes():
    text = (
        "Lee [la guía](https://example.test/guia) o https://example.test/x\n"
        "```python\nprint('secreto')\n```\n> cita importante"
    )
    assert clean_for_speech(text) == "Lee la guía o. cita importante."


def test_cleaning_ends_each_line_with_a_pause_and_collapses_whitespace():
    assert clean_for_speech("Primera línea\n\n\nSegunda   línea\t\tfinal") == (
        "Primera línea. Segunda línea final."
    )
    assert clean_for_speech("¿Seguro?\nSí!") == "¿Seguro? Sí!"


def test_cleaning_never_speaks_the_voice_echo_line():
    reply = "🎙️ Te entendí: «hola qué tal»\n\nRespuesta real"
    assert clean_for_speech(reply) == "Respuesta real."


def test_cleaning_text_with_nothing_speakable_is_empty():
    assert clean_for_speech("👍 🎉\n- \n```\ncode\n```") == ""


def test_speakable_text_under_the_limit_is_unchanged():
    spoken, truncated = speakable_text("Hola. Adiós.", max_chars=200)
    assert (spoken, truncated) == ("Hola. Adiós.", False)


def test_speakable_text_over_the_limit_cuts_at_a_sentence_boundary():
    text = "Primera frase corta. " + "Segunda frase bastante más larga que sigue. " * 10
    spoken, truncated = speakable_text(text, max_chars=200)
    assert truncated is True
    assert spoken.endswith(" " + TRUNCATION_NOTE)
    assert len(spoken) <= 200
    body = spoken.removesuffix(" " + TRUNCATION_NOTE)
    assert body.endswith(".")
    assert text.startswith(body)


def test_speakable_text_without_sentence_boundary_cuts_at_a_word():
    text = "palabra " * 100
    spoken, truncated = speakable_text(text, max_chars=200)
    assert truncated is True
    body = spoken.removesuffix(" " + TRUNCATION_NOTE)
    assert body.endswith("palabra…")
    assert len(spoken) <= 200


# ---------------------------------------------------------- WAV -> MP3 (PyAV)
def test_wav_is_encoded_to_mp3_in_memory():
    mp3 = wav_to_mp3(sine_wav(seconds=0.5))
    assert mp3[:3] == b"ID3" or mp3[0] == 0xFF
    assert mp3_duration(mp3) == pytest.approx(0.5, abs=0.1)


def test_invalid_wav_raises_a_synthesis_error_without_details():
    with pytest.raises(SynthesisError) as info:
        wav_to_mp3(b"not a wav at all")
    assert "not a wav" not in str(info.value)


# ------------------------------------------------------------- Piper adapter
class FakePiperVoice:
    """Mimics `piper.PiperVoice.synthesize_wav`: writes a mono 16-bit WAV."""

    def __init__(self, delay: float = 0.0, fail: bool = False):
        self.delay = delay
        self.fail = fail
        self.texts: list[str] = []
        self.calls_kwargs: list[dict] = []
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def synthesize_wav(self, text, wav_file, **kwargs):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.texts.append(text)
            self.calls_kwargs.append(kwargs)
            time.sleep(self.delay)
            if self.fail:
                raise RuntimeError(f"onnx failure on {text}")
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x00\x10" * (22050 // 4))
        finally:
            with self._guard:
                self.active -= 1


def voice_files(tmp_path: Path, name: str = "es_ES-davefx-medium") -> Path:
    (tmp_path / f"{name}.onnx").write_bytes(b"onnx")
    (tmp_path / f"{name}.onnx.json").write_text("{}", encoding="utf-8")
    return tmp_path


def make_piper(tmp_path: Path, voice: FakePiperVoice, loads: list) -> PiperSynthesizer:
    def loader(path):
        loads.append(path)
        return voice

    return PiperSynthesizer(
        voice_name="es_ES-davefx-medium", voice_dir=str(tmp_path), voice_loader=loader
    )


def test_piper_loads_the_voice_once_from_the_voice_dir_and_returns_mp3(tmp_path):
    loads: list = []
    voice = FakePiperVoice()
    piper = make_piper(voice_files(tmp_path), voice, loads)
    first = piper.synthesize("Hola")
    piper.synthesize("Adiós")
    assert loads == [tmp_path / "es_ES-davefx-medium.onnx"]
    assert voice.texts == ["Hola", "Adiós"]
    assert mp3_duration(first) == pytest.approx(0.25, abs=0.1)
    assert piper.loaded is True


def test_piper_without_speaker_calls_the_voice_as_before(tmp_path):
    voice = FakePiperVoice()
    make_piper(voice_files(tmp_path), voice, []).synthesize("Hola")
    assert voice.calls_kwargs == [{}]


def test_piper_speaks_with_the_configured_speaker(tmp_path):
    voice = FakePiperVoice()
    piper = PiperSynthesizer(
        voice_name="es_ES-davefx-medium",
        voice_dir=str(voice_files(tmp_path)),
        speaker_id=1,
        voice_loader=lambda path: voice,
    )
    audio = piper.synthesize("Hola")
    assert mp3_duration(audio) == pytest.approx(0.25, abs=0.1)
    [kwargs] = voice.calls_kwargs
    assert kwargs["syn_config"].speaker_id == 1


def test_piper_without_voice_files_is_unavailable(tmp_path):
    loads: list = []
    piper = make_piper(tmp_path, FakePiperVoice(), loads)
    with pytest.raises(SynthesisUnavailableError):
        piper.synthesize("Hola")
    assert loads == []
    assert piper.loaded is False


def test_piper_loader_failure_is_unavailable_and_retried_later(tmp_path):
    calls = []

    def broken(path):
        calls.append(path)
        raise OSError("corrupt model")

    piper = PiperSynthesizer(
        voice_name="es_ES-davefx-medium", voice_dir=str(voice_files(tmp_path)), voice_loader=broken
    )
    for _ in range(2):
        with pytest.raises(SynthesisUnavailableError) as info:
            piper.synthesize("Hola")
        assert "corrupt" not in str(info.value)
    assert len(calls) == 2


def test_piper_inference_errors_never_echo_the_text(tmp_path):
    piper = make_piper(voice_files(tmp_path), FakePiperVoice(fail=True), [])
    with pytest.raises(SynthesisError) as info:
        piper.synthesize("texto privado")
    assert "privado" not in str(info.value)
    assert not isinstance(info.value, SynthesisUnavailableError)


def test_piper_synthesis_is_serialized(tmp_path):
    voice = FakePiperVoice(delay=0.05)
    piper = make_piper(voice_files(tmp_path), voice, [])
    threads = [threading.Thread(target=piper.synthesize, args=(f"t{i}",)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert voice.max_active == 1
    assert sorted(voice.texts) == ["t0", "t1", "t2"]


def test_piper_warm_up_loads_in_background(tmp_path):
    release = threading.Event()
    loads = []

    def slow(path):
        release.wait(timeout=5)
        loads.append(path)
        return FakePiperVoice()

    piper = PiperSynthesizer(
        voice_name="es_ES-davefx-medium", voice_dir=str(voice_files(tmp_path)), voice_loader=slow
    )
    thread = piper.warm_up()
    assert piper.loaded is False
    release.set()
    thread.join(timeout=5)
    assert piper.loaded is True and len(loads) == 1


def test_piper_warm_up_failure_does_not_raise(tmp_path):
    piper = make_piper(tmp_path, FakePiperVoice(), [])  # no voice files
    piper.warm_up().join(timeout=5)
    assert piper.loaded is False


# --------------------------------------------------- real voice (optional)
REAL_VOICE_DIR = Path(os.environ.get("PIPER_TEST_VOICE_DIR", "data/piper"))
REAL_VOICE = "es_ES-davefx-medium"


@pytest.mark.skipif(
    not (REAL_VOICE_DIR / f"{REAL_VOICE}.onnx").is_file(),
    reason="Piper voice files not present (download with python -m piper.download_voices)",
)
def test_real_piper_voice_speaks_spanish_as_mp3():
    piper = PiperSynthesizer(voice_name=REAL_VOICE, voice_dir=str(REAL_VOICE_DIR))
    mp3 = piper.synthesize("Hola, esto es una prueba de voz.")
    assert 1.0 < mp3_duration(mp3) < 6.0


def test_piper_speaker_outside_the_voice_is_unavailable_at_load(tmp_path, caplog):
    voice = FakePiperVoice()
    voice.config = SimpleNamespace(num_speakers=1)
    piper = PiperSynthesizer(
        voice_name="es_ES-davefx-medium",
        voice_dir=str(voice_files(tmp_path)),
        speaker_id=1,
        voice_loader=lambda path: voice,
    )
    with caplog.at_level(logging.WARNING, logger="personal_sparring"):
        piper.warm_up().join(timeout=5)
    warnings = [r for r in caplog.records if r.getMessage() == "tts.voice_unavailable"]
    assert len(warnings) == 1
    assert "speaker" in warnings[0].fields["reason"]
    with pytest.raises(SynthesisUnavailableError):
        piper.synthesize("Hola")
    assert voice.texts == []
    assert piper.loaded is False


def test_piper_speaker_inside_the_voice_loads(tmp_path):
    voice = FakePiperVoice()
    voice.config = SimpleNamespace(num_speakers=2)
    piper = PiperSynthesizer(
        voice_name="es_ES-davefx-medium",
        voice_dir=str(voice_files(tmp_path)),
        speaker_id=1,
        voice_loader=lambda path: voice,
    )
    piper.synthesize("Hola")
    assert voice.texts == ["Hola"]

"""Speech-to-text port: settings, factory, FakeTranscriber and the faster-whisper adapter.

The adapter is exercised with an injected model factory: tests never load a real model.
"""

from __future__ import annotations

import io
import threading
import time
from types import SimpleNamespace

import av
import numpy as np
import pytest
from pydantic import ValidationError

from personal_sparring.config import Settings
from personal_sparring.stt.base import (
    AudioTooLongError,
    FakeTranscriber,
    TranscriptionError,
    TranscriptionUnavailableError,
    UnavailableTranscriber,
)
from personal_sparring.stt.factory import build_transcriber
from personal_sparring.stt.faster_whisper_client import (
    SAMPLE_RATE,
    FasterWhisperTranscriber,
    decode_audio,
)
from tests.conftest import TEST_SECRET


def settings_for(**overrides) -> Settings:
    values = {"webhook_secret": TEST_SECRET, "allowed_chat_ids": "1"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


# ------------------------------------------------------------------ settings
def test_voice_settings_defaults():
    settings = settings_for()
    assert settings.stt_provider == "faster_whisper"
    assert settings.whisper_model == "small"
    assert settings.whisper_model_dir == "data/whisper"
    assert settings.whisper_cpu_threads == 4
    assert settings.voice_max_seconds == 300
    assert settings.voice_max_bytes == 10 * 1024 * 1024


def test_voice_settings_read_from_environment(monkeypatch):
    monkeypatch.setenv("WEBHOOK_SECRET", TEST_SECRET)
    monkeypatch.setenv("ALLOWED_CHAT_IDS", "1")
    monkeypatch.setenv("STT_PROVIDER", "none")
    monkeypatch.setenv("WHISPER_MODEL", "base")
    monkeypatch.setenv("WHISPER_MODEL_DIR", "/opt/whisper-models")
    monkeypatch.setenv("WHISPER_CPU_THREADS", "2")
    monkeypatch.setenv("VOICE_MAX_SECONDS", "60")
    monkeypatch.setenv("VOICE_MAX_BYTES", "2048")
    settings = Settings(_env_file=None)
    assert (
        settings.stt_provider,
        settings.whisper_model,
        settings.whisper_model_dir,
        settings.whisper_cpu_threads,
        settings.voice_max_seconds,
        settings.voice_max_bytes,
    ) == ("none", "base", "/opt/whisper-models", 2, 60, 2048)


@pytest.mark.parametrize(
    "overrides",
    [
        {"stt_provider": "openai"},
        {"whisper_cpu_threads": 0},
        {"voice_max_seconds": 0},
        {"voice_max_bytes": 0},
        {"voice_max_pending": 0},
        {"whisper_model": ""},
    ],
)
def test_invalid_voice_settings_are_rejected(overrides):
    with pytest.raises(ValidationError):
        settings_for(**overrides)


# ------------------------------------------------------------------- factory
def test_factory_fake_provider_returns_fake_transcriber():
    transcriber = build_transcriber(settings_for(stt_provider="fake"))
    assert isinstance(transcriber, FakeTranscriber)
    assert transcriber.transcribe(b"abc", mime_type="audio/ogg") == "nota de voz de prueba"


def test_factory_none_provider_reports_voice_unavailable():
    transcriber = build_transcriber(settings_for(stt_provider="none"))
    assert isinstance(transcriber, UnavailableTranscriber)
    with pytest.raises(TranscriptionUnavailableError):
        transcriber.transcribe(b"abc", mime_type="audio/ogg")


def test_factory_default_builds_faster_whisper_lazily_from_settings(tmp_path):
    settings = settings_for(
        whisper_model="tiny",
        whisper_model_dir=str(tmp_path),
        whisper_cpu_threads=3,
        voice_max_seconds=90,
    )
    transcriber = build_transcriber(settings)
    assert isinstance(transcriber, FasterWhisperTranscriber)
    assert (
        transcriber.model_name,
        transcriber.model_dir,
        transcriber.cpu_threads,
        transcriber.max_seconds,
    ) == ("tiny", str(tmp_path), 3, 90)
    assert transcriber.loaded is False  # nothing loaded at startup


# ---------------------------------------------------------- FakeTranscriber
def test_fake_transcriber_records_calls_and_can_fail():
    fake = FakeTranscriber(transcript=lambda audio: f"{len(audio)} bytes")
    assert fake.transcribe(b"1234", mime_type="audio/ogg") == "4 bytes"
    assert [(c.size, c.mime_type) for c in fake.calls] == [(4, "audio/ogg")]

    failing = FakeTranscriber(error=TranscriptionError("boom"))
    with pytest.raises(TranscriptionError):
        failing.transcribe(b"x", mime_type="audio/ogg")


# ---------------------------------------------------------- faster-whisper adapter
class FakeWhisperModel:
    """Mimics `faster_whisper.WhisperModel.transcribe`: lazy segment generator."""

    def __init__(self, texts=(" Hola", " mundo. "), delay: float = 0.0, fail: bool = False):
        self.texts = texts
        self.delay = delay
        self.fail = fail
        self.calls: list[dict] = []
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def transcribe(self, audio, **kwargs):
        self.calls.append({"audio": audio, **kwargs})

        def segments():
            with self._guard:
                self.active += 1
                self.max_active = max(self.max_active, self.active)
            try:
                if self.fail:
                    raise RuntimeError("decoder exploded with private words")
                for text in self.texts:
                    time.sleep(self.delay)
                    yield SimpleNamespace(text=text)
            finally:
                with self._guard:
                    self.active -= 1

        return segments(), SimpleNamespace(duration=1.0)


def fake_decoder(data: bytes, *, max_seconds: float | None = None) -> np.ndarray:
    """Stands in for PyAV in adapter tests: one float sample per input byte."""
    return np.frombuffer(data, dtype=np.uint8).astype(np.float32) / 255.0


def make_adapter(model: FakeWhisperModel, loads: list, tmp_path, **kwargs):
    def factory(model_ref, **options):
        loads.append((model_ref, options))
        return model

    return FasterWhisperTranscriber(
        model_name="small",
        model_dir=str(tmp_path),
        cpu_threads=4,
        model_factory=factory,
        decoder=kwargs.pop("decoder", fake_decoder),
        **kwargs,
    )


def test_adapter_loads_model_once_with_cpu_int8_options(tmp_path):
    loads: list = []
    model = FakeWhisperModel()
    adapter = make_adapter(model, loads, tmp_path)
    assert adapter.transcribe(b"audio-1", mime_type="audio/ogg") == "Hola mundo."
    assert adapter.transcribe(b"audio-2", mime_type="audio/ogg") == "Hola mundo."
    assert len(loads) == 1
    model_ref, options = loads[0]
    assert model_ref == "small"  # not baked locally: resolved by name
    assert options == {
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 4,
        "download_root": str(tmp_path),
    }
    assert adapter.loaded is True


def test_adapter_prefers_a_model_baked_into_the_model_dir(tmp_path):
    (tmp_path / "small").mkdir()
    loads: list = []
    make_adapter(FakeWhisperModel(), loads, tmp_path).transcribe(b"a", mime_type="audio/ogg")
    assert loads[0][0] == str(tmp_path / "small")


def test_adapter_transcribes_the_decoded_array_in_spanish_with_vad(tmp_path):
    model = FakeWhisperModel()
    make_adapter(model, [], tmp_path).transcribe(b"opus-bytes", mime_type="audio/ogg")
    call = model.calls[0]
    # The adapter decodes itself (faster-whisper 1.2.1's own decoder breaks on PyAV 19):
    # the model only ever receives an in-memory float32 array, never a path.
    assert isinstance(call["audio"], np.ndarray)
    np.testing.assert_array_equal(call["audio"], fake_decoder(b"opus-bytes"))
    assert call["language"] == "es"
    assert call["vad_filter"] is True


def test_adapter_undecodable_audio_is_a_transcription_error(tmp_path):
    model = FakeWhisperModel()
    adapter = make_adapter(model, [], tmp_path, decoder=decode_audio)
    for payload in (b"", b"definitely not an audio container"):
        with pytest.raises(TranscriptionError) as excinfo:
            adapter.transcribe(payload, mime_type="audio/ogg")
        assert not isinstance(excinfo.value, TranscriptionUnavailableError)
    assert model.calls == []


def test_adapter_serializes_transcriptions(tmp_path):
    model = FakeWhisperModel(delay=0.05)
    adapter = make_adapter(model, [], tmp_path)
    results: list[str] = []
    threads = [
        threading.Thread(
            target=lambda: results.append(adapter.transcribe(b"a", mime_type="audio/ogg"))
        )
        for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == ["Hola mundo."] * 3
    assert model.max_active == 1


def test_adapter_model_load_failure_is_unavailable_and_retried_later(tmp_path):
    attempts = []

    def broken_factory(model_ref, **options):
        attempts.append(model_ref)
        raise OSError("model files missing")

    adapter = FasterWhisperTranscriber(
        model_name="small", model_dir=str(tmp_path), cpu_threads=4, model_factory=broken_factory
    )
    for _ in range(2):
        with pytest.raises(TranscriptionUnavailableError):
            adapter.transcribe(b"a", mime_type="audio/ogg")
    assert len(attempts) == 2
    assert adapter.loaded is False


def test_adapter_decoding_failure_is_a_transcription_error_without_details(tmp_path):
    adapter = make_adapter(FakeWhisperModel(fail=True), [], tmp_path)
    with pytest.raises(TranscriptionError) as excinfo:
        adapter.transcribe(b"a", mime_type="audio/ogg")
    assert not isinstance(excinfo.value, TranscriptionUnavailableError)
    assert "private" not in str(excinfo.value)


def test_default_model_factory_uses_faster_whisper(tmp_path, monkeypatch):
    faster_whisper = pytest.importorskip("faster_whisper")
    created = []

    class RecordingWhisperModel(FakeWhisperModel):
        def __init__(self, model_ref, **options):
            super().__init__()
            created.append((model_ref, options))

    monkeypatch.setattr(faster_whisper, "WhisperModel", RecordingWhisperModel)
    adapter = FasterWhisperTranscriber(
        model_name="small", model_dir=str(tmp_path), cpu_threads=2, decoder=fake_decoder
    )
    assert adapter.transcribe(b"a", mime_type="audio/ogg") == "Hola mundo."
    assert created == [
        (
            "small",
            {
                "device": "cpu",
                "compute_type": "int8",
                "cpu_threads": 2,
                "download_root": str(tmp_path),
            },
        )
    ]


def test_adapter_warm_up_loads_the_model_in_the_background(tmp_path):
    loads: list = []
    adapter = make_adapter(FakeWhisperModel(), loads, tmp_path)
    thread = adapter.warm_up()
    thread.join(timeout=5)
    assert adapter.loaded is True
    adapter.transcribe(b"a", mime_type="audio/ogg")
    assert len(loads) == 1  # the warm-up model is reused


def test_adapter_warm_up_failure_is_swallowed_and_retried_on_first_note(tmp_path):
    attempts = []

    def broken_factory(model_ref, **options):
        attempts.append(model_ref)
        raise OSError("model files missing")

    adapter = FasterWhisperTranscriber(
        model_name="small", model_dir=str(tmp_path), cpu_threads=4, model_factory=broken_factory
    )
    adapter.warm_up().join(timeout=5)
    assert adapter.loaded is False
    with pytest.raises(TranscriptionUnavailableError):
        adapter.transcribe(b"a", mime_type="audio/ogg")
    assert len(attempts) == 2


# ------------------------------------------------------------- PyAV decoding
def encode_tone(container: str, codec: str, *, rate: int, layout: str, seconds: float) -> bytes:
    """Synthetic 440 Hz tone encoded in memory with PyAV (no files, no network)."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=container) as output:
        stream = output.add_stream(codec, rate=rate, layout=layout)
        channels = 2 if layout == "stereo" else 1
        total = int(rate * seconds)
        t = np.arange(total) / rate
        wave = (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16)
        samples = np.repeat(wave[np.newaxis, :], channels, axis=0)
        frame_size = 960
        for start in range(0, total, frame_size):
            chunk = np.ascontiguousarray(samples[:, start : start + frame_size])
            frame = av.AudioFrame.from_ndarray(chunk, format="s16p", layout=layout)
            frame.sample_rate = rate
            frame.pts = start
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)
    return buffer.getvalue()


def test_decode_audio_resamples_wav_to_mono_16khz_float32():
    data = encode_tone("wav", "pcm_s16le", rate=8000, layout="stereo", seconds=0.5)
    samples = decode_audio(data)
    assert SAMPLE_RATE == 16000
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert abs(len(samples) - 8000) <= 64  # 0.5 s at 16 kHz
    assert 0.1 < float(np.abs(samples).max()) <= 1.0


def test_decode_audio_reads_telegram_style_ogg_opus():
    data = encode_tone("ogg", "libopus", rate=48000, layout="mono", seconds=1.0)
    samples = decode_audio(data)
    assert samples.dtype == np.float32
    assert abs(len(samples) - 16000) <= 800  # ~1 s at 16 kHz (codec padding aside)


@pytest.mark.parametrize("payload", [b"", b"not audio at all", b"OggS" + bytes(64)])
def test_decode_audio_rejects_empty_or_corrupt_input(payload):
    with pytest.raises(TranscriptionError):
        decode_audio(payload)


def test_decode_audio_stops_once_the_real_duration_exceeds_the_limit():
    # The declared Telegram duration is client data: the decoded length is what counts.
    three_seconds = encode_tone("wav", "pcm_s16le", rate=8000, layout="mono", seconds=3.0)
    with pytest.raises(AudioTooLongError):
        decode_audio(three_seconds, max_seconds=1)
    # One second of tolerance absorbs rounding of the declared duration.
    one_and_a_half = encode_tone("wav", "pcm_s16le", rate=8000, layout="mono", seconds=1.5)
    assert abs(len(decode_audio(one_and_a_half, max_seconds=1)) - 24000) <= 64
    assert len(decode_audio(three_seconds)) > 40000  # no limit: decodes everything


def test_adapter_rejects_audio_longer_than_the_limit_before_inference(tmp_path):
    model = FakeWhisperModel()
    adapter = make_adapter(model, [], tmp_path, decoder=decode_audio, max_seconds=1)
    audio = encode_tone("ogg", "libopus", rate=48000, layout="mono", seconds=3.0)
    with pytest.raises(AudioTooLongError):
        adapter.transcribe(audio, mime_type="audio/ogg")
    assert model.calls == []  # a truncated note is never transcribed

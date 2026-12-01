"""Build the configured speech-to-text engine (no model is loaded here)."""

from __future__ import annotations

from personal_sparring.config import Settings
from personal_sparring.stt.base import FakeTranscriber, Transcriber, UnavailableTranscriber
from personal_sparring.stt.faster_whisper_client import FasterWhisperTranscriber


def build_transcriber(settings: Settings) -> Transcriber:
    if settings.stt_provider == "fake":
        return FakeTranscriber()
    if settings.stt_provider == "none":
        return UnavailableTranscriber()
    return FasterWhisperTranscriber(
        model_name=settings.whisper_model,
        model_dir=settings.whisper_model_dir,
        cpu_threads=settings.whisper_cpu_threads,
        max_seconds=settings.voice_max_seconds,
    )

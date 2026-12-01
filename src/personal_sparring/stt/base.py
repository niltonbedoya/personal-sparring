"""Provider-agnostic speech-to-text port and its test doubles.

Audio is handled in memory only: transcribers never write it to disk, a database or logs.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol


class TranscriptionError(RuntimeError):
    """The audio could not be transcribed. Messages never carry audio or transcript text."""


class TranscriptionUnavailableError(TranscriptionError):
    """No speech-to-text engine is available (disabled, or the model cannot be loaded)."""


class Transcriber(Protocol):
    def transcribe(self, audio: bytes, *, mime_type: str) -> str: ...


@dataclass(frozen=True)
class TranscriptionCall:
    size: int
    mime_type: str


@dataclass
class FakeTranscriber:
    """Deterministic transcriber for tests and `STT_PROVIDER=fake` (no model, no network)."""

    transcript: str | Callable[[bytes], str] = "nota de voz de prueba"
    error: Exception | None = None
    calls: list[TranscriptionCall] = field(default_factory=list)

    def transcribe(self, audio: bytes, *, mime_type: str) -> str:
        self.calls.append(TranscriptionCall(size=len(audio), mime_type=mime_type))
        if self.error is not None:
            raise self.error
        if callable(self.transcript):
            return self.transcript(audio)
        return self.transcript


class UnavailableTranscriber:
    """Used when STT_PROVIDER=none: every voice note gets the "voice not available" reply."""

    def transcribe(self, audio: bytes, *, mime_type: str) -> str:
        raise TranscriptionUnavailableError("speech-to-text disabled")


class AudioTooLongError(TranscriptionError):
    """The decoded audio is longer than VOICE_MAX_SECONDS (whatever the client declared)."""

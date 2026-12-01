"""Provider-agnostic text-to-speech port and its test doubles (S3).

Synthesizers return MP3 bytes in memory: audio is never written to disk, a database or logs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

MP3_MIME_TYPE = "audio/mpeg"


class SynthesisError(RuntimeError):
    """The text could not be spoken. Messages never carry the text being synthesized."""


class SynthesisUnavailableError(SynthesisError):
    """No text-to-speech engine is available (voice files missing or cannot be loaded)."""


class SynthesisDisabledError(SynthesisUnavailableError):
    """TTS_PROVIDER=none: replies stay text-only by configuration, not by failure."""


class Synthesizer(Protocol):
    def synthesize(self, text: str) -> bytes:
        """Return the spoken `text` as MP3 bytes."""
        ...


@dataclass
class FakeSynthesizer:
    """Deterministic synthesizer for tests and `TTS_PROVIDER=fake` (no voice, no network)."""

    error: Exception | None = None
    delay: float = 0.0
    texts: list[str] = field(default_factory=list)

    def synthesize(self, text: str) -> bytes:
        self.texts.append(text)
        if self.delay:
            time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return b"FAKE-MP3:" + text.encode("utf-8")


class UnavailableSynthesizer:
    """Used when TTS_PROVIDER=none: voice turns are answered with text only."""

    def synthesize(self, text: str) -> bytes:
        raise SynthesisDisabledError("text-to-speech disabled")

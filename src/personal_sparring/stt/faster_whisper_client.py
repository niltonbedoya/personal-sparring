"""Local speech-to-text with faster-whisper (CTranslate2, CPU, int8).

- The model loads lazily (or through `warm_up` at startup, in a background thread) and is
  reused afterwards.
- Transcriptions are serialized: the target server has 2 cores, so running two at once
  would only make both slower. Callers run this off the event loop (background thread).
- Audio stays in memory. It is decoded here with PyAV into a mono 16 kHz float32 array:
  faster-whisper 1.2.1's own decoder fails on PyAV 19 (`metadata_errors` keyword).
"""

from __future__ import annotations

import io
import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import av
import numpy as np

from personal_sparring.observability.logging import log_event
from personal_sparring.stt.base import (
    AudioTooLongError,
    TranscriptionError,
    TranscriptionUnavailableError,
)

logger = logging.getLogger("personal_sparring.stt")

LANGUAGE = "es"
SAMPLE_RATE = 16000
DURATION_TOLERANCE_SECONDS = 1.0

ModelFactory = Callable[..., Any]
Decoder = Callable[..., np.ndarray]  # (audio, *, max_seconds) -> mono 16 kHz float32


def decode_audio(data: bytes, *, max_seconds: float | None = None) -> np.ndarray:
    """Decode any container PyAV reads (Telegram sends OGG/Opus) to mono 16 kHz float32.

    With `max_seconds`, decoding stops as soon as the audio is longer than the limit (plus
    `DURATION_TOLERANCE_SECONDS`): the declared Telegram duration is client data, and a
    truncated note must never be transcribed as if it were complete.
    """
    max_samples = (
        None if max_seconds is None else (max_seconds + DURATION_TOLERANCE_SECONDS) * SAMPLE_RATE
    )
    parts: list[np.ndarray] = []
    decoded = 0

    def keep(chunk: np.ndarray) -> None:
        nonlocal decoded
        decoded += chunk.size
        if max_samples is not None and decoded > max_samples:
            raise AudioTooLongError("decoded audio exceeds the voice limit")
        parts.append(chunk)

    try:
        with av.open(io.BytesIO(data)) as container:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(audio=0):
                for out in resampler.resample(frame):
                    keep(out.to_ndarray().reshape(-1))
            for out in resampler.resample(None):
                keep(out.to_ndarray().reshape(-1))
    except AudioTooLongError:
        raise
    except Exception as exc:  # noqa: BLE001 - empty, truncated or non-audio payloads
        raise TranscriptionError(f"undecodable audio ({type(exc).__name__})") from None
    if not parts:
        raise TranscriptionError("undecodable audio (no samples)")
    return np.concatenate(parts).astype(np.float32) / 32768.0


def _load_faster_whisper(model_ref: str, **options: Any) -> Any:
    from faster_whisper import WhisperModel  # heavy import: only when voice is used

    return WhisperModel(model_ref, **options)


class FasterWhisperTranscriber:
    def __init__(
        self,
        *,
        model_name: str,
        model_dir: str,
        cpu_threads: int,
        model_factory: ModelFactory | None = None,
        decoder: Decoder = decode_audio,
        max_seconds: float | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_dir = model_dir
        self.cpu_threads = cpu_threads
        self._factory = model_factory or _load_faster_whisper
        self._decoder = decoder
        self.max_seconds = max_seconds
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _model_ref(self) -> str:
        # A model baked into the image lives in `<model_dir>/<model_name>`; otherwise the
        # name is resolved (and cached) by faster-whisper under `download_root`.
        baked = Path(self.model_dir) / self.model_name
        return str(baked) if baked.is_dir() else self.model_name

    def _ensure_model(self) -> Any:
        if self._model is None:
            try:
                self._model = self._factory(
                    self._model_ref(),
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=self.cpu_threads,
                    download_root=self.model_dir,
                )
            except Exception as exc:  # noqa: BLE001 - missing files, offline, bad model name
                raise TranscriptionUnavailableError(
                    f"whisper model unavailable ({type(exc).__name__})"
                ) from None
        return self._model

    def warm_up(self) -> threading.Thread:
        """Load the model in a daemon thread so the first voice note does not pay for it.
        Never blocks startup; a failure is logged and retried on the first voice note."""

        def load() -> None:
            try:
                with self._lock:
                    self._ensure_model()
                log_event(logger, "stt.model_loaded", model=self.model_name)
            except TranscriptionUnavailableError as exc:
                log_event(logger, "stt.model_unavailable", level=logging.WARNING, reason=str(exc))

        thread = threading.Thread(target=load, name="whisper-warm-up", daemon=True)
        thread.start()
        return thread

    def transcribe(self, audio: bytes, *, mime_type: str) -> str:
        with self._lock:
            model = self._ensure_model()
            samples = self._decoder(audio, max_seconds=self.max_seconds)
            try:
                segments, _info = model.transcribe(samples, language=LANGUAGE, vad_filter=True)
                # Segments are generated lazily: inference happens while iterating.
                text = "".join(segment.text for segment in segments)
            except Exception as exc:  # noqa: BLE001 - inference errors
                # Only the type: error messages could echo recognized words.
                raise TranscriptionError(f"transcription failed ({type(exc).__name__})") from None
        return " ".join(text.split())

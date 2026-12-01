"""Local text-to-speech with Piper (ONNX, CPU) and in-memory MP3/Opus encoding (PyAV).

- The voice (`<voice_dir>/<voice>.onnx` + `.onnx.json`) loads lazily, or through `warm_up`
  at startup in a background thread, and is reused afterwards.
- Syntheses are serialized: the target server has 2 cores, so two at once would only make
  both slower. Callers run this off the event loop.
- Piper writes a WAV into memory; PyAV re-encodes it, also in memory, to MP3 (64 kbit/s,
  audio files) or OGG/Opus (32 kbit/s, 48 kHz mono: the format of Telegram voice notes).
"""

from __future__ import annotations

import io
import logging
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import av

from personal_sparring.observability.logging import log_event
from personal_sparring.tts.base import SynthesisError, SynthesisUnavailableError

logger = logging.getLogger("personal_sparring.tts")

MP3_BIT_RATE = 64000
OPUS_BIT_RATE = 32000
OPUS_RATE = 48000

AudioFormat = Literal["mp3", "ogg_opus"]

VoiceLoader = Callable[[Path], Any]


def wav_to_mp3(wav: bytes) -> bytes:
    """Re-encode a WAV (as Piper writes it) to MP3, entirely in memory."""
    try:
        with av.open(io.BytesIO(wav), format="wav") as source:
            rate = source.streams.audio[0].rate
            out_buffer = io.BytesIO()
            with av.open(out_buffer, "w", format="mp3") as target:
                stream = target.add_stream("mp3", rate=rate)
                stream.bit_rate = MP3_BIT_RATE
                for frame in source.decode(audio=0):
                    for packet in stream.encode(frame):
                        target.mux(packet)
                for packet in stream.encode(None):
                    target.mux(packet)
    except Exception as exc:  # noqa: BLE001 - malformed WAV or encoder failure
        raise SynthesisError(f"mp3 encoding failed ({type(exc).__name__})") from None
    return out_buffer.getvalue()


def wav_to_ogg_opus(wav: bytes) -> bytes:
    """Re-encode a WAV to OGG/Opus (48 kHz mono), the format of Telegram voice notes."""
    try:
        with av.open(io.BytesIO(wav), format="wav") as source:
            out_buffer = io.BytesIO()
            with av.open(out_buffer, "w", format="ogg") as target:
                stream = target.add_stream("libopus", rate=OPUS_RATE)
                stream.bit_rate = OPUS_BIT_RATE
                stream.layout = "mono"
                resampler = av.AudioResampler(format="s16", layout="mono", rate=OPUS_RATE)
                for frame in source.decode(audio=0):
                    for resampled in resampler.resample(frame):
                        for packet in stream.encode(resampled):
                            target.mux(packet)
                for resampled in resampler.resample(None):
                    for packet in stream.encode(resampled):
                        target.mux(packet)
                for packet in stream.encode(None):
                    target.mux(packet)
    except Exception as exc:  # noqa: BLE001 - malformed WAV or encoder failure
        raise SynthesisError(f"opus encoding failed ({type(exc).__name__})") from None
    return out_buffer.getvalue()


def _load_piper_voice(path: Path) -> Any:
    from piper import PiperVoice  # heavy import (onnxruntime): only when voice is used

    return PiperVoice.load(str(path))


class PiperSynthesizer:
    def __init__(
        self,
        *,
        voice_name: str,
        voice_dir: str,
        speaker_id: int | None = None,
        audio_format: AudioFormat = "mp3",
        voice_loader: VoiceLoader | None = None,
    ) -> None:
        self.voice_name = voice_name
        self.voice_dir = voice_dir
        self.speaker_id = speaker_id
        self.audio_format = audio_format
        self._loader = voice_loader or _load_piper_voice
        self._voice: Any = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._voice is not None

    def _ensure_voice(self) -> Any:
        if self._voice is None:
            model = Path(self.voice_dir) / f"{self.voice_name}.onnx"
            config = Path(f"{model}.json")
            if not (model.is_file() and config.is_file()):
                raise SynthesisUnavailableError("piper voice files not found")
            try:
                voice = self._loader(model)
            except Exception as exc:  # noqa: BLE001 - corrupt files, onnxruntime errors
                raise SynthesisUnavailableError(
                    f"piper voice unavailable ({type(exc).__name__})"
                ) from None
            self._check_speaker(voice)
            self._voice = voice
        return self._voice

    def _check_speaker(self, voice: Any) -> None:
        """A speaker the voice does not have would fail every synthesis: refuse it at load,
        so the warm-up logs it once instead of each reply silently falling back to text."""
        speakers = getattr(getattr(voice, "config", None), "num_speakers", None)
        if self.speaker_id is not None and speakers is not None and self.speaker_id >= speakers:
            raise SynthesisUnavailableError(
                f"piper speaker {self.speaker_id} not in voice ({speakers} speakers)"
            )

    def warm_up(self) -> threading.Thread:
        """Load the voice in a daemon thread so the first spoken reply does not pay for it.
        Never blocks startup; a failure is logged and retried on the next voice reply."""

        def load() -> None:
            try:
                with self._lock:
                    self._ensure_voice()
                log_event(logger, "tts.voice_loaded", voice=self.voice_name)
            except SynthesisUnavailableError as exc:
                log_event(logger, "tts.voice_unavailable", level=logging.WARNING, reason=str(exc))

        thread = threading.Thread(target=load, name="piper-warm-up", daemon=True)
        thread.start()
        return thread

    def _synthesis_options(self) -> dict[str, Any]:
        if self.speaker_id is None:
            return {}
        from piper.config import SynthesisConfig  # only needed for multi-speaker voices

        return {"syn_config": SynthesisConfig(speaker_id=self.speaker_id)}

    def synthesize(self, text: str) -> bytes:
        with self._lock:
            voice = self._ensure_voice()
            buffer = io.BytesIO()
            try:
                with wave.open(buffer, "wb") as wav:
                    voice.synthesize_wav(text, wav, **self._synthesis_options())
            except Exception as exc:  # noqa: BLE001 - inference errors
                # Only the type: error messages could echo the text.
                raise SynthesisError(f"synthesis failed ({type(exc).__name__})") from None
        encode = wav_to_ogg_opus if self.audio_format == "ogg_opus" else wav_to_mp3
        return encode(buffer.getvalue())

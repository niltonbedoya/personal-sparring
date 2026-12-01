"""Build the configured text-to-speech engine (no voice is loaded here)."""

from __future__ import annotations

from personal_sparring.config import Settings
from personal_sparring.tts.base import FakeSynthesizer, Synthesizer, UnavailableSynthesizer
from personal_sparring.tts.piper_client import PiperSynthesizer


def build_synthesizer(settings: Settings) -> Synthesizer:
    if settings.tts_provider == "fake":
        return FakeSynthesizer()
    if settings.tts_provider == "none":
        return UnavailableSynthesizer()
    return PiperSynthesizer(
        voice_name=settings.piper_voice,
        voice_dir=settings.piper_voice_dir,
        speaker_id=settings.piper_speaker_id,
        # Voice notes (sent by the API with the bot token) must be OGG/Opus.
        audio_format="ogg_opus" if settings.telegram_bot_token else "mp3",
    )

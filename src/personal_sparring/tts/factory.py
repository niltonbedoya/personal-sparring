"""Build the configured text-to-speech engine (no voice is loaded here)."""

from __future__ import annotations

from personal_sparring.config import Settings
from personal_sparring.tts.base import FakeSynthesizer, Synthesizer, UnavailableSynthesizer
from personal_sparring.tts.google_client import GoogleSynthesizer
from personal_sparring.tts.piper_client import PiperSynthesizer


def build_synthesizer(settings: Settings) -> Synthesizer:
    if settings.tts_provider == "fake":
        return FakeSynthesizer()
    if settings.tts_provider == "none":
        return UnavailableSynthesizer()
    # Voice notes (sent by the API with the bot token) must be OGG/Opus.
    audio_format = "ogg_opus" if settings.telegram_bot_token else "mp3"
    if settings.tts_provider == "google":
        key = settings.google_tts_api_key
        return GoogleSynthesizer(
            api_key=key.get_secret_value() if key else None,
            voice=settings.google_tts_voice,
            audio_format=audio_format,
            timeout=settings.tts_timeout_seconds,
        )
    return PiperSynthesizer(
        voice_name=settings.piper_voice,
        voice_dir=settings.piper_voice_dir,
        speaker_id=settings.piper_speaker_id,
        audio_format=audio_format,
    )

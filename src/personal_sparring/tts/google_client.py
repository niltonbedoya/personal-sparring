"""Google Cloud Text-to-Speech adapter (`TTS_PROVIDER=google`).

- One REST call per reply (`text:synthesize`), authenticated with an API key sent in the
  `X-Goog-Api-Key` header (never in the URL, so it cannot leak through request logs).
- Google returns the audio already encoded: MP3 for audio files or OGG/Opus for Telegram
  voice notes, so nothing is re-encoded locally.
- Audio stays in memory. Errors carry only the type or HTTP status, never the text.
- The text of the reply leaves the server (cloud processing, like the LLM call); nothing
  is stored by this adapter.
"""

from __future__ import annotations

import base64
import binascii

import httpx

from personal_sparring.tts.base import SynthesisError, SynthesisUnavailableError
from personal_sparring.tts.piper_client import AudioFormat

GOOGLE_TTS_URL = "https://texttospeech.googleapis.com/v1/text:synthesize"
_ENCODINGS: dict[str, str] = {"mp3": "MP3", "ogg_opus": "OGG_OPUS"}


def language_of(voice: str) -> str:
    """'es-ES-Chirp3-HD-Aoede' -> 'es-ES'."""
    parts = voice.split("-")
    if len(parts) < 3:
        raise ValueError("voice name must start with a language code, e.g. es-ES-…")
    return f"{parts[0]}-{parts[1]}"


class GoogleSynthesizer:
    def __init__(
        self,
        *,
        api_key: str | None,
        voice: str,
        audio_format: AudioFormat = "mp3",
        timeout: float = 60,
        client: httpx.Client | None = None,
    ) -> None:
        self.voice = voice
        self.language = language_of(voice)
        self.audio_format = audio_format
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    def _payload(self, text: str) -> dict:
        return {
            "input": {"text": text},
            "voice": {"languageCode": self.language, "name": self.voice},
            "audioConfig": {"audioEncoding": _ENCODINGS[self.audio_format]},
        }

    def synthesize(self, text: str) -> bytes:
        if not self._api_key:
            raise SynthesisUnavailableError("GOOGLE_TTS_API_KEY is not set")
        headers = {"X-Goog-Api-Key": self._api_key}
        try:
            if self._client is not None:
                response = self._client.post(
                    GOOGLE_TTS_URL, json=self._payload(text), headers=headers
                )
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(
                        GOOGLE_TTS_URL, json=self._payload(text), headers=headers
                    )
        except httpx.HTTPError as exc:
            raise SynthesisError(f"google tts request failed ({type(exc).__name__})") from None
        if response.status_code in (401, 403):
            raise SynthesisUnavailableError(
                f"google tts rejected the credentials (HTTP {response.status_code})"
            )
        if response.status_code != 200:
            raise SynthesisError(f"google tts failed (HTTP {response.status_code})")
        try:
            audio = base64.b64decode(response.json()["audioContent"], validate=True)
        except (ValueError, KeyError, TypeError, binascii.Error):
            raise SynthesisError("google tts returned no audio") from None
        if not audio:
            raise SynthesisError("google tts returned no audio")
        return audio

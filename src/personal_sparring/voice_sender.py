"""Outbound voice notes: the one message the API sends to Telegram directly.

n8n's Telegram node has no sendVoice, and an audio file (sendAudio) joins the client's
music playlist, so Telegram auto-plays older audios when one ends. With TELEGRAM_BOT_TOKEN
set, spoken replies are posted to the Bot API's sendVoice as OGG/Opus; everything else,
including the text of the same reply, still goes through n8n.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import httpx

TELEGRAM_API_URL = "https://api.telegram.org"
VOICE_FILENAME = "respuesta.ogg"
VOICE_MIME_TYPE = "audio/ogg"


class VoiceSendError(RuntimeError):
    """The voice note was not delivered. Messages never carry the token or the URL."""


class VoiceSender(Protocol):
    def send_voice(self, chat_id: int, audio: bytes) -> None: ...


class TelegramVoiceSender:
    def __init__(
        self,
        *,
        token: str,
        timeout: httpx.Timeout | None = None,
        base_url: str = TELEGRAM_API_URL,
        client: httpx.Client | None = None,
    ) -> None:
        self._url = f"{base_url}/bot{token}/sendVoice"
        # Short on purpose: the text of the reply waits for this call.
        self.timeout = timeout or httpx.Timeout(15.0, connect=5.0)
        self._client = client or httpx.Client(timeout=self.timeout)

    def send_voice(self, chat_id: int, audio: bytes) -> None:
        try:
            response = self._client.post(
                self._url,
                data={"chat_id": str(chat_id)},
                files={"voice": (VOICE_FILENAME, audio, VOICE_MIME_TYPE)},
            )
        except httpx.HTTPError as exc:
            # The exception text and request URL embed the token: report the type only.
            raise VoiceSendError(f"telegram sendVoice failed ({type(exc).__name__})") from None
        try:
            accepted = response.status_code == 200 and response.json().get("ok") is True
        except ValueError:
            accepted = False
        if not accepted:
            raise VoiceSendError(f"telegram sendVoice failed (HTTP {response.status_code})")


@dataclass
class RecordingVoiceSender:
    """Test double: records (chat_id, audio); `error` makes every send fail."""

    error: Exception | None = None
    on_send: Callable[[], None] | None = None
    sent: list[tuple[int, bytes]] = field(default_factory=list)

    def send_voice(self, chat_id: int, audio: bytes) -> None:
        if self.on_send is not None:
            self.on_send()
        if self.error is not None:
            raise self.error
        self.sent.append((chat_id, audio))

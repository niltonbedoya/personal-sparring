"""Outbound delivery to n8n (which relays to Telegram).

Plain text only (no parse_mode): Markdown parsing errors in Telegram would drop messages.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, Field, field_validator

from personal_sparring.observability.logging import log_event

logger = logging.getLogger("personal_sparring.notifier")

TELEGRAM_TEXT_LIMIT = 4096


def check_callback_bytes(value: str) -> str:
    if len(value.encode("utf-8")) > 64:
        raise ValueError("callback_data exceeds Telegram's 64-byte limit")
    return value


class Button(BaseModel):
    text: str = Field(min_length=1, max_length=64)
    callback_data: str = Field(min_length=1, max_length=64)

    @field_validator("callback_data")
    @classmethod
    def _callback_bytes(cls, value: str) -> str:
        return check_callback_bytes(value)


class OutboundMessage(BaseModel):
    chat_id: int
    text: str
    kind: Literal["reply", "reminder", "digest", "system"] = "reply"
    idempotency_key: str = Field(min_length=1, max_length=200)
    # The n8n workflow renders exactly two inline buttons in a single row.
    buttons: list[Button] | None = Field(default=None, min_length=2, max_length=2)
    # How the user wrote the message this answers ("voice" lets n8n reply with audio later).
    input_mode: Literal["text", "voice"] = "text"

    @field_validator("text")
    @classmethod
    def _truncate(cls, value: str) -> str:
        return value[:TELEGRAM_TEXT_LIMIT]


class DeliveryError(RuntimeError):
    """Outbound delivery failed (after retries for transient errors)."""


class Notifier(Protocol):
    def send(self, message: OutboundMessage) -> None: ...


_RETRYABLE_STATUS = {408, 425, 429}


class N8nNotifier:
    def __init__(
        self,
        *,
        url: str,
        secret: str,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
        retry_delays: Sequence[float] = (1.0, 3.0),
    ) -> None:
        if not url:
            raise ValueError("N8N_OUTBOUND_WEBHOOK_URL is required")
        if not secret:
            raise ValueError("N8N_OUTBOUND_SECRET is required")
        self._url = url
        self._secret = secret
        self._client = httpx.Client(timeout=timeout, transport=transport)
        self._retry_delays = tuple(retry_delays)

    def send(self, message: OutboundMessage) -> None:
        payload = message.model_dump(mode="json")
        headers = {"X-Webhook-Secret": self._secret}
        attempts = len(self._retry_delays) + 1
        for attempt in range(attempts):
            reason: str
            try:
                response = self._client.post(self._url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                reason = type(exc).__name__
            else:
                if response.is_success:
                    log_event(logger, "outbound.sent", kind=message.kind, attempt=attempt + 1)
                    return
                reason = f"http_{response.status_code}"
                if response.status_code < 500 and response.status_code not in _RETRYABLE_STATUS:
                    log_event(logger, "outbound.rejected", level=logging.WARNING, reason=reason)
                    raise DeliveryError(reason)
            log_event(
                logger, "outbound.retry", level=logging.WARNING, reason=reason, attempt=attempt + 1
            )
            if attempt < attempts - 1:
                time.sleep(self._retry_delays[attempt])
        raise DeliveryError(f"delivery failed after {attempts} attempts ({reason})")


@dataclass
class RecordingNotifier:
    """Test double. `fail_times` makes the first N sends raise DeliveryError."""

    fail_times: int = 0
    sent: list[OutboundMessage] = field(default_factory=list)
    attempts: int = 0

    def send(self, message: OutboundMessage) -> None:
        self.attempts += 1
        if self.fail_times > 0:
            self.fail_times -= 1
            raise DeliveryError("simulated failure")
        self.sent.append(message)

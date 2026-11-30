"""Outbound notifier to n8n: authenticated, idempotency key, explicit failures."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from personal_sparring.notifier import (
    Button,
    DeliveryError,
    N8nNotifier,
    OutboundMessage,
    RecordingNotifier,
)

URL = "http://n8n.test/webhook/outbound"
SECRET = "outbound-secret-0123456789"


def make_notifier(handler) -> N8nNotifier:
    return N8nNotifier(
        url=URL,
        secret=SECRET,
        timeout=5,
        transport=httpx.MockTransport(handler),
        retry_delays=(0, 0),
    )


def test_send_posts_json_with_secret_header_and_buttons():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["secret"] = request.headers.get("X-Webhook-Secret")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True})

    message = OutboundMessage(
        chat_id=42,
        text="Hola",
        kind="reply",
        idempotency_key="reply:1",
        buttons=[
            Button(text="Guardar", callback_data="chronicle:save:abc"),
            Button(text="Descartar", callback_data="chronicle:discard:abc"),
        ],
    )
    make_notifier(handler).send(message)

    assert seen["url"] == URL
    assert seen["secret"] == SECRET
    assert seen["body"]["chat_id"] == 42
    assert seen["body"]["text"] == "Hola"
    assert seen["body"]["kind"] == "reply"
    assert seen["body"]["idempotency_key"] == "reply:1"
    assert seen["body"]["buttons"] == [
        {"text": "Guardar", "callback_data": "chronicle:save:abc"},
        {"text": "Descartar", "callback_data": "chronicle:discard:abc"},
    ]


@pytest.mark.parametrize("count", [1, 3])
def test_outbound_buttons_must_be_exactly_two_for_the_n8n_keyboard(count):
    """The n8n workflow renders a fixed two-button row; any other count would fail there."""
    buttons = [Button(text=f"b{i}", callback_data=f"x:{i}") for i in range(count)]
    with pytest.raises(ValidationError):
        OutboundMessage(chat_id=1, text="t", idempotency_key="k", buttons=buttons)


def test_send_retries_transient_failures_then_succeeds():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(503) if len(attempts) < 3 else httpx.Response(200)

    make_notifier(handler).send(OutboundMessage(chat_id=1, text="x", idempotency_key="k"))
    assert len(attempts) == 3


def test_send_raises_delivery_error_after_exhausting_retries():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    with pytest.raises(DeliveryError):
        make_notifier(handler).send(OutboundMessage(chat_id=1, text="x", idempotency_key="k"))


def test_client_errors_are_not_retried():
    attempts = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(401)

    with pytest.raises(DeliveryError):
        make_notifier(handler).send(OutboundMessage(chat_id=1, text="x", idempotency_key="k"))
    assert len(attempts) == 1


def test_network_errors_become_delivery_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    with pytest.raises(DeliveryError):
        make_notifier(handler).send(OutboundMessage(chat_id=1, text="x", idempotency_key="k"))


def test_missing_url_or_secret_is_rejected():
    with pytest.raises(ValueError):
        N8nNotifier(url="", secret=SECRET, timeout=5)
    with pytest.raises(ValueError):
        N8nNotifier(url=URL, secret="", timeout=5)


def test_message_text_is_truncated_to_telegram_limit():
    message = OutboundMessage(chat_id=1, text="a" * 5000, idempotency_key="k")
    assert len(message.text) == 4096


def test_recording_notifier_keeps_sent_messages():
    notifier = RecordingNotifier()
    notifier.send(OutboundMessage(chat_id=1, text="x", idempotency_key="k"))
    assert [m.text for m in notifier.sent] == ["x"]


def test_button_callback_data_is_limited_to_64_utf8_bytes():
    with pytest.raises(ValueError):
        Button(text="x", callback_data="ñ" * 40)
    assert Button(text="x", callback_data="a" * 64).callback_data == "a" * 64

"""ODD: structured logs that never leak secrets or private content (LLM02/LLM06)."""

from __future__ import annotations

import io
import json
import logging

from personal_sparring.observability.logging import (
    JsonFormatter,
    hash_user_id,
    log_event,
    sanitize,
)


def capture_logger() -> tuple[logging.Logger, io.StringIO]:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("personal_sparring.test_capture")
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger, stream


def test_sensitive_keys_are_redacted_recursively():
    data = {
        "api_key": "abc",
        "nested": {"X-Webhook-Secret": "zzz", "Authorization": "Bearer t", "ok": 1},
        "items": [{"password": "p"}],
    }
    clean = sanitize(data)
    assert clean["api_key"] == "***"
    assert clean["nested"]["X-Webhook-Secret"] == "***"
    assert clean["nested"]["Authorization"] == "***"
    assert clean["nested"]["ok"] == 1
    assert clean["items"][0]["password"] == "***"


def test_secret_patterns_inside_strings_are_redacted():
    text = (
        "key sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUV "
        "bot 123456789:AAHfakeTelegramTokenValue_1234567890ab "
        "auth Bearer abc.def.ghi"
    )
    clean = sanitize(text)
    assert "sk-ant-api03-ABCDEFGHIJKLMNOPQRSTUV" not in clean
    assert "AAHfakeTelegramTokenValue" not in clean
    assert "abc.def.ghi" not in clean


def test_log_event_emits_json_with_event_and_fields():
    logger, stream = capture_logger()
    log_event(logger, "node.completed", node="laboral", duration_ms=12, token="secret-x")
    record = json.loads(stream.getvalue())
    assert record["event"] == "node.completed"
    assert record["node"] == "laboral"
    assert record["duration_ms"] == 12
    assert record["token"] == "***"
    assert record["level"] == "INFO"
    assert "ts" in record


def test_user_id_hash_is_stable_and_not_reversible():
    hashed = hash_user_id("user-123")
    assert hashed == hash_user_id("user-123")
    assert "user-123" not in hashed
    assert len(hashed) == 12


def test_printf_style_message_args_are_redacted():
    logger, stream = capture_logger()
    logger.info("calling with %s", "sk-ant-api03-ABCDEFGHIJKLMNOP")
    assert "sk-ant-api03-ABCDEFGHIJKLMNOP" not in stream.getvalue()


def test_exception_field_values_are_redacted():
    logger, stream = capture_logger()
    log_event(logger, "x", error=RuntimeError("401 for Bearer abc.def.ghi"))
    assert "abc.def.ghi" not in stream.getvalue()


def test_telegram_bot_url_token_is_redacted():
    url = "https://api.telegram.org/bot123456789:AAHfakeTelegramTokenValue_1234567890ab/sendMessage"
    assert "AAHfakeTelegramTokenValue" not in sanitize(url)

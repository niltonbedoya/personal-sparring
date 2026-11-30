"""Settings contract: fail fast on missing/weak secrets, strict parsing, safe defaults."""

import pytest
from pydantic import ValidationError

from personal_sparring.config import Settings

STRONG_SECRET = "s" * 32


def make(**overrides) -> Settings:
    values = {"webhook_secret": STRONG_SECRET, "allowed_chat_ids": "111"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_missing_webhook_secret_fails_fast(monkeypatch):
    monkeypatch.delenv("WEBHOOK_SECRET", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, allowed_chat_ids="111")


def test_short_webhook_secret_is_rejected():
    with pytest.raises(ValidationError):
        make(webhook_secret="short")


def test_allowed_chat_ids_parsed_from_csv_with_negative_ids():
    settings = make(allowed_chat_ids=" 123, -456 ,789")
    assert settings.allowed_chat_ids == frozenset({123, -456, 789})


def test_allowed_chat_ids_rejects_non_numeric_values():
    with pytest.raises(ValidationError):
        make(allowed_chat_ids="123,abc")


def test_settings_read_from_environment(monkeypatch):
    monkeypatch.setenv("WEBHOOK_SECRET", STRONG_SECRET)
    monkeypatch.setenv("ALLOWED_CHAT_IDS", "42")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    settings = Settings(_env_file=None)
    assert settings.allowed_chat_ids == frozenset({42})
    assert settings.llm_provider == "gemini"


def test_defaults_are_local_first():
    settings = make()
    assert settings.llm_provider == "anthropic"
    assert settings.timezone == "Europe/Madrid"
    assert settings.database_url == "sqlite:///data/sparring_local.db"


def test_invalid_timezone_is_rejected():
    with pytest.raises(ValidationError):
        make(timezone="Mars/Olympus")


def test_unknown_llm_provider_is_rejected():
    with pytest.raises(ValidationError):
        make(llm_provider="skynet")


def test_secrets_are_not_exposed_in_repr():
    settings = make(anthropic_api_key="sk-ant-very-secret-value")
    rendered = repr(settings) + str(settings.model_dump())
    assert STRONG_SECRET not in rendered
    assert "sk-ant-very-secret-value" not in rendered


def test_whitespace_only_secret_is_rejected():
    with pytest.raises(ValidationError):
        make(webhook_secret=" " * 20)


@pytest.mark.parametrize("raw", ["1_000", "١٢٣", "12a", "+-3"])
def test_chat_ids_must_be_ascii_integers(raw):
    with pytest.raises(ValidationError):
        make(allowed_chat_ids=raw)


def test_outbound_timeout_exceeds_n8n_telegram_timeout():
    # n8n waits up to 10 s for Telegram; the API must wait longer to avoid duplicate sends.
    assert make().outbound_timeout_seconds > 10

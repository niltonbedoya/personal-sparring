"""LLM port: FakeLLM for tests, structured outputs with one repair, provider mapping."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from personal_sparring.config import Settings
from personal_sparring.llm.base import (
    FakeLLM,
    LLMError,
    LLMUnavailableError,
    Message,
    OfflineLLM,
    complete_structured,
)
from personal_sparring.llm.factory import build_llm
from personal_sparring.llm.litellm_client import LiteLLMClient, resolve_model
from tests.conftest import TEST_SECRET


class Verdict(BaseModel):
    verdict: str
    score: int


def settings_for(**overrides) -> Settings:
    values = {"webhook_secret": TEST_SECRET, "allowed_chat_ids": "1"}
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_fake_llm_returns_scripted_responses_per_purpose_and_records_calls():
    llm = FakeLLM({"classify": ["one", "two"]})
    assert llm.complete([Message("user", "hi")], purpose="classify") == "one"
    assert llm.complete([Message("user", "again")], purpose="classify") == "two"
    assert [c.purpose for c in llm.calls] == ["classify", "classify"]
    assert llm.calls[0].messages[0].content == "hi"


def test_fake_llm_fails_loudly_when_unscripted():
    llm = FakeLLM({})
    with pytest.raises(AssertionError):
        llm.complete([Message("user", "x")], purpose="unknown")


def test_fake_llm_accepts_callables():
    llm = FakeLLM({"echo": lambda messages: messages[-1].content.upper()})
    assert llm.complete([Message("user", "hola")], purpose="echo") == "HOLA"


def test_structured_output_parses_json_inside_code_fence():
    llm = FakeLLM({"audit": ['```json\n{"verdict": "APPROVED", "score": 9}\n```']})
    result = complete_structured(llm, [Message("user", "x")], Verdict, purpose="audit")
    assert result == Verdict(verdict="APPROVED", score=9)


def test_structured_output_repairs_once_then_succeeds():
    llm = FakeLLM({"audit": ["not json", '{"verdict": "REJECTED", "score": 2}']})
    result = complete_structured(llm, [Message("user", "x")], Verdict, purpose="audit")
    assert result.verdict == "REJECTED"
    assert len(llm.calls) == 2
    assert "JSON" in llm.calls[1].messages[-1].content


def test_structured_output_gives_up_after_repair_attempt():
    llm = FakeLLM({"audit": ["nope", "still nope"]})
    with pytest.raises(LLMError):
        complete_structured(llm, [Message("user", "x")], Verdict, purpose="audit")


def test_offline_llm_raises_unavailable():
    with pytest.raises(LLMUnavailableError):
        OfflineLLM().complete([Message("user", "x")], purpose="any")


@pytest.mark.parametrize(
    ("provider", "expected_prefix"),
    [
        ("anthropic", "anthropic/"),
        ("gemini", "gemini/"),
        ("openrouter", "openrouter/"),
        ("openai", "openai/"),
        ("ollama", "ollama/"),
    ],
)
def test_default_model_is_namespaced_by_provider(provider, expected_prefix):
    assert resolve_model(settings_for(llm_provider=provider)).startswith(expected_prefix)


def test_explicit_model_overrides_default():
    settings = settings_for(llm_provider="anthropic", llm_model="anthropic/claude-opus-5-5")
    assert resolve_model(settings) == "anthropic/claude-opus-5-5"


def test_build_llm_requires_api_key_for_cloud_provider():
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        build_llm(settings_for(llm_provider="anthropic"))


def test_build_llm_fake_provider_is_offline():
    assert isinstance(build_llm(settings_for(llm_provider="fake")), OfflineLLM)


def test_build_llm_ollama_needs_no_key():
    assert isinstance(build_llm(settings_for(llm_provider="ollama")), LiteLLMClient)


def test_litellm_client_passes_key_model_and_messages(monkeypatch):
    captured = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    monkeypatch.setattr("personal_sparring.llm.litellm_client.litellm.completion", fake_completion)
    settings = settings_for(llm_provider="anthropic", anthropic_api_key="sk-ant-test-key-123")
    client = LiteLLMClient(settings)
    answer = client.complete([Message("system", "s"), Message("user", "u")], purpose="x")
    assert answer == "ok"
    assert captured["api_key"] == "sk-ant-test-key-123"
    assert captured["model"].startswith("anthropic/")
    assert captured["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]


def test_litellm_client_wraps_provider_errors(monkeypatch):
    def boom(**_kwargs):
        raise RuntimeError("provider exploded with key sk-ant-secret-zzz")

    monkeypatch.setattr("personal_sparring.llm.litellm_client.litellm.completion", boom)
    client = LiteLLMClient(settings_for(llm_provider="anthropic", anthropic_api_key="sk-ant-k"))
    with pytest.raises(LLMError) as exc:
        client.complete([Message("user", "u")], purpose="x")
    assert "sk-ant-secret-zzz" not in str(exc.value)


def test_litellm_redacts_messages_in_exceptions():
    import litellm

    assert litellm.redact_messages_in_exceptions is True


def _capture_completion(monkeypatch) -> dict:
    captured: dict = {}

    def fake_completion(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))])

    monkeypatch.setattr("personal_sparring.llm.litellm_client.litellm.completion", fake_completion)
    return captured


def test_litellm_client_omits_temperature_by_default(monkeypatch):
    # Some models (e.g. claude-sonnet-5-5) reject any temperature but 1: by default the
    # provider's own default is used and no temperature is sent.
    captured = _capture_completion(monkeypatch)
    client = LiteLLMClient(settings_for(llm_provider="anthropic", anthropic_api_key="sk-ant-k"))
    client.complete([Message("user", "u")], purpose="x")
    assert "temperature" not in captured
    assert settings_for().llm_temperature is None


def test_litellm_client_sends_explicit_temperature_and_drops_unsupported_params(monkeypatch):
    captured = _capture_completion(monkeypatch)
    settings = settings_for(
        llm_provider="anthropic", anthropic_api_key="sk-ant-k", llm_temperature=0.3
    )
    LiteLLMClient(settings).complete([Message("user", "u")], purpose="x")
    assert captured["temperature"] == 0.3
    assert captured["drop_params"] is True

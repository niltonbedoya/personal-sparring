"""LiteLLM adapter: one client for Anthropic, Gemini, OpenRouter, OpenAI and Ollama."""

from __future__ import annotations

import os
from collections.abc import Sequence

# Privacy / offline: use the bundled model cost map instead of fetching it at import time.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm  # noqa: E402

from personal_sparring.config import Settings
from personal_sparring.llm.base import LLMError, Message

# Privacy: never echo prompts in provider exceptions or debug output.
litellm.redact_messages_in_exceptions = True
litellm.suppress_debug_info = True

DEFAULT_MODELS = {
    "anthropic": "anthropic/claude-sonnet-5-5",
    "gemini": "gemini/gemini-2.5-flash",
    "openrouter": "openrouter/anthropic/claude-sonnet-4.5",
    "openai": "openai/gpt-4.1-mini",
    "ollama": "ollama/llama3.1",
}


def resolve_model(settings: Settings) -> str:
    if settings.llm_model:
        return settings.llm_model
    try:
        return DEFAULT_MODELS[settings.llm_provider]
    except KeyError as exc:
        raise ValueError(f"no default model for provider {settings.llm_provider}") from exc


def _api_key(settings: Settings) -> str | None:
    secret = {
        "anthropic": settings.anthropic_api_key,
        "gemini": settings.gemini_api_key,
        "openrouter": settings.openrouter_api_key,
        "openai": settings.openai_api_key,
    }.get(settings.llm_provider)
    return secret.get_secret_value() if secret else None


class LiteLLMClient:
    def __init__(self, settings: Settings) -> None:
        self.model = resolve_model(settings)
        self._api_key = _api_key(settings)
        self._api_base = settings.ollama_base_url if settings.llm_provider == "ollama" else None
        self._temperature = settings.llm_temperature
        self._timeout = settings.llm_timeout_seconds

    def complete(self, messages: Sequence[Message], *, purpose: str) -> str:
        kwargs: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "timeout": self._timeout,
            "num_retries": 2,
        }
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
            # A model that does not support the value (or the parameter) ignores it
            # instead of failing every call.
            kwargs["drop_params"] = True
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self._api_base:
            kwargs["api_base"] = self._api_base
        try:
            response = litellm.completion(**kwargs)
            content = response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001 - provider errors are heterogeneous
            # `from None`: provider messages may echo keys or prompts; never chain them.
            raise LLMError(f"llm call failed ({type(exc).__name__}) purpose={purpose}") from None
        if not content:
            raise LLMError(f"empty llm response purpose={purpose}")
        return content

"""Build the configured LLM client (fail fast on missing credentials)."""

from __future__ import annotations

from personal_sparring.config import Settings
from personal_sparring.llm.base import LLMClient, OfflineLLM
from personal_sparring.llm.litellm_client import LiteLLMClient

_KEY_ENV = {
    "anthropic": ("anthropic_api_key", "ANTHROPIC_API_KEY"),
    "gemini": ("gemini_api_key", "GEMINI_API_KEY"),
    "openrouter": ("openrouter_api_key", "OPENROUTER_API_KEY"),
    "openai": ("openai_api_key", "OPENAI_API_KEY"),
}


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "fake":
        return OfflineLLM()
    if settings.llm_provider in _KEY_ENV:
        attr, env_name = _KEY_ENV[settings.llm_provider]
        if getattr(settings, attr) is None:
            raise ValueError(f"{env_name} is required for LLM_PROVIDER={settings.llm_provider}")
    return LiteLLMClient(settings)

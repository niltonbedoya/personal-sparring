"""Application settings loaded from environment / `.env`.

Secrets have no defaults: the app refuses to start without them (OWASP A05).
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_CHAT_ID = re.compile(r"-?[0-9]+", re.ASCII)

LLMProvider = Literal["anthropic", "gemini", "openrouter", "openai", "ollama", "fake"]
STTProvider = Literal["faster_whisper", "fake", "none"]
TTSProvider = Literal["piper", "google", "fake", "none"]
ReplyStyle = Literal["conversation", "structured"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    # --- Security ---
    webhook_secret: SecretStr = Field(min_length=16)
    allowed_chat_ids: Annotated[frozenset[int], NoDecode] = Field(min_length=1)

    # --- Persistence ---
    database_url: str = "sqlite:///data/sparring_local.db"
    checkpoint_db_path: str = "data/checkpoints.db"

    # --- LLM ---
    llm_provider: LLMProvider = "anthropic"
    llm_model: str | None = None
    # None: the model's own default (some models, e.g. claude-sonnet-5-5, only accept 1).
    llm_temperature: float | None = Field(default=None, ge=0, le=1)
    llm_timeout_seconds: float = Field(default=60, gt=0)
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"
    # "conversation": short, flowing replies; the Case A/B blocks only come as the summary
    # (/resumen, an explicit request or a closed topic). "structured": blocks every turn.
    reply_style: ReplyStyle = "conversation"
    # Every N new conversational messages, distill topics, decisions and pending items
    # into the structured memory (one extra LLM call per domain). 0 disables it.
    memory_every_messages: int = Field(default=8, ge=0)

    # --- Outbound (n8n) ---
    n8n_outbound_webhook_url: str | None = None
    n8n_outbound_secret: SecretStr | None = None
    # Must exceed n8n's own Telegram timeout (10 s) so a slow send is not retried twice.
    outbound_timeout_seconds: float = Field(default=30, gt=0)

    # --- Voice (local speech-to-text) ---
    stt_provider: STTProvider = "faster_whisper"
    whisper_model: str = Field(default="small", min_length=1)
    # Local dev default is git-ignored; the Docker image bakes the model elsewhere.
    whisper_model_dir: str = Field(default="data/whisper", min_length=1)
    whisper_cpu_threads: int = Field(default=4, ge=1)
    voice_max_seconds: int = Field(default=300, gt=0)
    voice_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    # Voice notes waiting or being transcribed; more get a "busy" reply right away.
    voice_max_pending: int = Field(default=3, ge=1)

    # --- Voice replies (local text-to-speech) ---
    tts_provider: TTSProvider = "piper"
    piper_voice: str = Field(default="es_ES-davefx-medium", min_length=1)
    # Local dev default is git-ignored; the Docker image bakes the voice elsewhere.
    piper_voice_dir: str = Field(default="data/piper", min_length=1)
    # Speaker of a multi-speaker voice (e.g. es_ES-sharvard-medium: 0 = M, 1 = F); unset for
    # single-speaker voices.
    piper_speaker_id: int | None = Field(default=None, ge=0)
    # Google Cloud Text-to-Speech (TTS_PROVIDER=google): API key and voice name; the
    # language code is taken from the voice name ("es-ES-Chirp3-HD-Aoede" -> "es-ES").
    google_tts_api_key: SecretStr | None = None
    google_tts_voice: str = Field(
        default="es-ES-Chirp3-HD-Aoede", pattern=r"^[a-z]{2,3}-[A-Z]{2}-[A-Za-z0-9-]+$"
    )
    # When set, spoken replies are sent by the API as Telegram voice notes (sendVoice,
    # OGG/Opus); n8n's Telegram node has no sendVoice. Unset: MP3 audio file via n8n.
    telegram_bot_token: SecretStr | None = None
    # Longest text spoken aloud; longer replies are cut at a sentence (full text still sent).
    tts_max_chars: int = Field(default=1500, ge=200)
    tts_timeout_seconds: float = Field(default=60, gt=0)

    # --- Scheduling / locale ---
    timezone: str = "Europe/Madrid"
    weekly_digest_cron: str = "0 19 * * sun"
    reminder_poll_seconds: int = Field(default=30, ge=5)
    enable_scheduler: bool = True

    # --- Observability ---
    log_level: str = "INFO"

    @field_validator("webhook_secret")
    @classmethod
    def _secret_not_blank(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value().strip()) < 16:
            raise ValueError("WEBHOOK_SECRET must have at least 16 non-blank characters")
        return value

    @field_validator("allowed_chat_ids", mode="before")
    @classmethod
    def _parse_chat_ids(cls, value: object) -> object:
        if isinstance(value, int):
            return frozenset({value})
        if isinstance(value, str):
            parts = [part.strip() for part in value.split(",") if part.strip()]
            if not all(_CHAT_ID.fullmatch(part) for part in parts):
                raise ValueError("ALLOWED_CHAT_IDS must be a comma-separated list of integers")
            return frozenset(int(part) for part in parts)
        return value

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone: {value}") from exc
        return value

    @field_validator("weekly_digest_cron")
    @classmethod
    def _validate_cron(cls, value: str) -> str:
        from apscheduler.triggers.cron import CronTrigger

        try:
            CronTrigger.from_crontab(value)
        except ValueError as exc:
            raise ValueError("WEEKLY_DIGEST_CRON must be a 5-field crontab expression") from exc
        # APScheduler counts weekdays from Monday (0 = mon) while crontab uses 0 = Sunday:
        # only day names (mon..sun) mean the same in both.
        if any(char.isdigit() for char in value.split()[4]):
            raise ValueError("WEEKLY_DIGEST_CRON weekday must use day names (mon..sun)")
        return value

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]

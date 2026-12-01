"""Inbound webhook contracts (payloads normalized by n8n from Telegram updates)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator

from personal_sparring.notifier import check_callback_bytes


class InboundMessage(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    update_id: int
    chat_id: int
    text: str = Field(min_length=1, max_length=4096)
    message_id: int | None = None
    from_name: str | None = Field(default=None, max_length=128)


class InboundCallback(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    update_id: int
    chat_id: int
    callback_id: str = Field(min_length=1, max_length=128)
    data: str = Field(min_length=1, max_length=64)
    message_id: int | None = None

    @field_validator("data")
    @classmethod
    def _data_bytes(cls, value: str) -> str:
        return check_callback_bytes(value)


class InboundVoice(BaseModel):
    """Metadata of a Telegram voice note (multipart fields sent by n8n with the audio)."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    update_id: int
    chat_id: int
    duration: int = Field(ge=0)  # seconds, as reported by Telegram
    mime_type: str = Field(default="audio/ogg", min_length=1, max_length=64)
    message_id: int | None = None
    date: int | None = None
    from_name: str | None = Field(default=None, max_length=128)


class InboundUnsupported(BaseModel):
    """A Telegram message that is neither text nor a voice note (photo, sticker, file…)."""

    model_config = ConfigDict(extra="ignore")

    update_id: int
    chat_id: int
    message_id: int | None = None


class Accepted(BaseModel):
    status: str

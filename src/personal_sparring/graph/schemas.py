"""Structured LLM contracts of the specialists, the onboarding extractor and the auditor.

Shape rules the auditor must judge (number of questions, length of the distillation,
referenced fronts) are deliberately NOT enforced here: a schema violation would hide them
as "invalid output" instead of producing an explicit, logged rejection reason (D5).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class CaseAResponse(BaseModel):
    """D3 Case A: work, business, time and load decisions."""

    destilado: str
    chequeo_carga: str
    frentes_referenciados: list[str] = Field(default_factory=list)
    sesgos_detectados: list[str] = Field(default_factory=list)
    preguntas_filtro: list[str]
    siguiente_paso: str


class CaseBResponse(BaseModel):
    """D3 Case B: personal conflicts and relationships."""

    hechos: str
    interpretaciones: str
    perspectiva_otro: str
    sesgo_respuesta: str
    necesidad_real: str
    respuesta_serena: str
    limite_sano: str


_FRONT_WEIGHTS = frozenset({"high", "medium", "low", "released", "unknown"})


class ExtractedFront(BaseModel):
    name: str
    weight: Literal["high", "medium", "low", "released", "unknown"] = "unknown"
    status: str = ""

    @field_validator("weight", mode="before")
    @classmethod
    def _unknown_weight(cls, value: object) -> str:
        """A weight outside the enum must not discard the whole extraction."""
        text = str(value or "").strip().casefold()
        return text if text in _FRONT_WEIGHTS else "unknown"


class FrontsExtraction(BaseModel):
    """D4 step 2: active fronts (with weight/status) extracted from the user's answer."""

    fronts: list[ExtractedFront] = Field(default_factory=list)


class ReminderExtraction(BaseModel):
    """D7: a reminder request as the LLM reads it. Every field is validated
    deterministically afterwards (dates, past values, defaults), never trusted as is."""

    task: str = ""
    due_local: str | None = None  # "YYYY-MM-DDTHH:MM" local, "YYYY-MM-DD" or null
    has_time: bool = False
    notify_local: str | None = None
    # At most one week before the event: larger values are invalid output.
    notify_offset_minutes: int | None = Field(default=None, ge=0, le=10080)
    # Follow-ups only: the message asks for a different reminder instead of answering.
    new_task: bool = False


class AuditVerdict(BaseModel):
    """D5: the auditor LLM's verdict on tone, grounding and injection obedience."""

    verdict: Literal["APPROVED", "REJECTED"]
    reasons: list[str] = Field(default_factory=list)


def _required_text(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("must not be empty")
    return value


class ChronicleDraft(BaseModel):
    """D6: a chronicle entry drafted from the recent conversation (only a proposal)."""

    category: Literal["decisiones_clave", "personas_dinamicas"]
    title: str
    summary: str
    learning: str = ""
    criterion: str = ""
    person: str | None = None

    @field_validator("category", mode="before")
    @classmethod
    def _fold_category(cls, value: object) -> object:
        return value.strip().casefold() if isinstance(value, str) else value

    @field_validator("title", "summary")
    @classmethod
    def _not_empty(cls, value: str) -> str:
        return _required_text(value)


_CHANGE_SYNONYMS = {
    "add": "add",
    "new": "add",
    "create": "add",
    "change": "change",
    "modify": "change",
    "edit": "change",
    "update": "change",
    "release": "release",
    "close": "release",
    "drop": "release",
    "remove": "release",
}


class FrontChange(BaseModel):
    """One change to an active front. `weight` outside the enum means "not stated"."""

    action: Literal["add", "change", "release"]
    name: str
    weight: Literal["high", "medium", "low", "released", "unknown"] | None = None
    status: str | None = None
    next_milestone: str | None = None

    @field_validator("action", mode="before")
    @classmethod
    def _action_synonyms(cls, value: object) -> object:
        text = str(value or "").strip().casefold()
        return _CHANGE_SYNONYMS.get(text, text)

    @field_validator("weight", mode="before")
    @classmethod
    def _known_weight(cls, value: object) -> str | None:
        text = str(value or "").strip().casefold()
        return text if text in _FRONT_WEIGHTS else None

    @field_validator("name")
    @classmethod
    def _name_required(cls, value: str) -> str:
        return _required_text(value)


class ProfileUpdate(BaseModel):
    """D6: front changes detected in a free-text `memoria` message (fronts only)."""

    changes: list[FrontChange] = Field(default_factory=list)


_MEMORY_KINDS = {
    "tema": "tema",
    "topic": "tema",
    "decision": "decision",
    "decisión": "decision",
    "pendiente": "pendiente",
    "pending": "pendiente",
    "todo": "pendiente",
    "task": "pendiente",
}


class ExtractedMemoryItem(BaseModel):
    """One topic, decision or pending item distilled from the conversation (S18)."""

    kind: Literal["tema", "decision", "pendiente"]
    title: str
    detail: str = ""
    front: str | None = None  # work: exact name of a recorded front
    person: str | None = None  # personal: name or role of the person involved
    related_to: str | None = None  # exact title of an item of the other domain

    @field_validator("kind", mode="before")
    @classmethod
    def _kind_synonyms(cls, value: object) -> object:
        text = str(value or "").strip().casefold()
        return _MEMORY_KINDS.get(text, text)

    @field_validator("title")
    @classmethod
    def _title_required(cls, value: str) -> str:
        return _required_text(value)


class MemoryExtraction(BaseModel):
    """S18: what a batch of conversation adds to one domain's working memory."""

    items: list[ExtractedMemoryItem] = Field(default_factory=list)
    # Exact titles of open pending items that the conversation shows as done.
    completed: list[str] = Field(default_factory=list)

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


class AuditVerdict(BaseModel):
    """D5: the auditor LLM's verdict on tone, grounding and injection obedience."""

    verdict: Literal["APPROVED", "REJECTED"]
    reasons: list[str] = Field(default_factory=list)

"""Deterministic user-facing replies (Spanish, the product language).

These never touch the LLM. Phase placeholders are replaced by later phases.
"""

from __future__ import annotations

from personal_sparring.domain.models import ActiveFront, FrontWeight, UserProfile

WELCOME_REPLY = (
    "👋 ¡Hola! Soy tu sparring cognitivo: te ayudo a pensar decisiones de trabajo y "
    "situaciones personales con criterio y sin complacencia.\n\n"
    "Muy pronto te haré unas pocas preguntas para conocerte. Si prefieres empezar ya, "
    "escribe /saltar.\n\n"
    "Escribe /ayuda para ver los comandos."
)

SKIP_ONBOARDING_REPLY = (
    "✅ Entrevista saltada. Ya puedes contarme cualquier decisión o situación. "
    "Usa /ayuda para ver los comandos."
)

HELP_REPLY = (
    "🧭 Comandos disponibles:\n"
    "/perfil — resumen de tu perfil\n"
    "/frentes — tus frentes activos\n"
    "/bitacora — proponer una entrada de bitácora\n"
    "/recordatorios — tus recordatorios\n"
    "/saltar — saltar la entrevista inicial\n"
    "/ayuda — esta ayuda\n\n"
    "También puedes escribirme libremente sobre una decisión de trabajo o una situación "
    "personal."
)

CHRONICLE_SOON_REPLY = (
    "📓 La bitácora estará disponible muy pronto. No se ha guardado ni descartado nada."
)

REMINDERS_SOON_REPLY = (
    "⏰ Los recordatorios estarán disponibles muy pronto. Todavía no he programado nada."
)

PROFILE_UPDATE_SOON_REPLY = (
    "🧠 Muy pronto podré actualizar tu perfil y tus frentes desde la conversación. "
    "Por ahora no he cambiado nada; usa /perfil o /frentes para consultarlos."
)

NO_PROFILE_REPLY = (
    "Aún no tengo tu perfil. Puedes contármelo poco a poco o importarlo desde tu archivo Markdown."
)

NO_FRONTS_REPLY = "No tienes frentes activos registrados."

SUMMARY_FIELD_MAX_CHARS = 300
_EMPTY = "—"

_WEIGHT_LABELS = {
    FrontWeight.HIGH: "alto",
    FrontWeight.MEDIUM: "medio",
    FrontWeight.LOW: "bajo",
    FrontWeight.RELEASED: "liberado",
    FrontWeight.UNKNOWN: "sin definir",
}
_WEIGHT_ORDER = list(_WEIGHT_LABELS)


def _short(text: str) -> str:
    text = " ".join(text.split())
    if not text:
        return _EMPTY
    if len(text) <= SUMMARY_FIELD_MAX_CHARS:
        return text
    return text[: SUMMARY_FIELD_MAX_CHARS - 1] + "…"


def profile_summary(profile: UserProfile | None, front_count: int) -> str:
    if profile is None:
        return NO_PROFILE_REPLY
    biases = "; ".join(profile.professional_biases)
    return "\n".join(
        [
            "🧑‍💼 Tu perfil",
            f"• Rol y contexto: {_short(profile.role_context)}",
            f"• Prioridades vitales: {_short(profile.life_priorities)}",
            f"• Estilo cognitivo: {_short(profile.cognitive_style)}",
            f"• Dinámicas relacionales: {_short(profile.relational_dynamics)}",
            f"• Sesgos profesionales: {_short(biases)}",
            f"• Frentes activos: {front_count} (usa /frentes para verlos)",
        ]
    )


def fronts_summary(fronts: list[ActiveFront]) -> str:
    if not fronts:
        return NO_FRONTS_REPLY
    ordered = sorted(fronts, key=lambda f: (_WEIGHT_ORDER.index(f.weight), f.name_key))
    lines = ["📋 Tus frentes activos"]
    for front in ordered:
        parts = [f"peso: {_WEIGHT_LABELS[front.weight]}"]
        if front.status:
            parts.append(f"estado: {_short(front.status)}")
        if front.next_milestone:
            parts.append(f"próximo hito: {_short(front.next_milestone)}")
        lines.append(f"• {front.name} — " + " · ".join(parts))
    return "\n".join(lines)

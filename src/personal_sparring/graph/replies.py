"""Deterministic user-facing replies (Spanish, the product language).

These never touch the LLM. Phase placeholders are replaced by later phases.
"""

from __future__ import annotations

from personal_sparring.domain.models import ActiveFront, FrontWeight, UserProfile
from personal_sparring.graph.schemas import CaseAResponse, CaseBResponse

# ------------------------------------------------------------- onboarding (D4, S5)
# Open questions: never assume a fixed profession or life situation.
ONBOARDING_Q1 = (
    "1/4 · Para empezar: ¿a qué te dedicas y en qué contexto te mueves ahora mismo? "
    "(trabajo, estudios, proyecto propio, cuidados… lo que aplique)"
)
ONBOARDING_Q2 = (
    "2/4 · ¿Qué frentes activos tienes ahora mismo? Para cada uno dime su peso "
    "(alto, medio o bajo) y su estado (por ejemplo: en curso, pausado, bloqueado)."
)
ONBOARDING_Q3 = "3/4 · ¿Cuáles son tus prioridades vitales en esta etapa?"
ONBOARDING_Q4 = (
    "4/4 · ¿Cómo describirías tu estilo cognitivo? Y cuando algo te presiona o te "
    "incomoda, ¿cuál es tu sesgo habitual de afrontamiento (evitar, controlar, ceder, "
    "rumiar…)?"
)

WELCOME_REPLY = (
    "👋 ¡Hola! Soy tu sparring cognitivo: te ayudo a pensar decisiones de trabajo y "
    "situaciones personales con criterio y sin complacencia.\n\n"
    "Te haré 4 preguntas breves para conocerte. Si prefieres empezar ya, escribe "
    "/saltar. Escribe /ayuda para ver los comandos.\n\n" + ONBOARDING_Q1
)

ACTIVE_GREETING_REPLY = (
    "👋 ¡Hola de nuevo! Cuéntame la decisión o situación que quieras pensar. "
    "Usa /ayuda para ver los comandos."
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


# --------------------------------------------------------- specialist rendering (D3)
CASE_A_HEADINGS = (
    "🧊 Destilado en frío",
    "⚖️ Chequeo de carga y sesgos",
    "❓ 3 preguntas filtro",
    "👣 Siguiente paso mínimo",
)


def _clean(text: str) -> str:
    return text.strip()


def render_case_a(answer: CaseAResponse) -> str:
    """Deterministic 4-block layout; the LLM only fills the fields."""
    check = [_clean(answer.chequeo_carga)]
    fronts = [f.strip() for f in answer.frentes_referenciados if f.strip()]
    biases = [b.strip() for b in answer.sesgos_detectados if b.strip()]
    if fronts:
        check.append("Frentes implicados: " + ", ".join(fronts))
    if biases:
        check.append("Sesgos detectados: " + "; ".join(biases))
    questions = [
        f"{number}. {_clean(question)}"
        for number, question in enumerate(answer.preguntas_filtro, start=1)
    ]
    blocks = [
        (CASE_A_HEADINGS[0], _clean(answer.destilado)),
        (CASE_A_HEADINGS[1], "\n".join(check)),
        (CASE_A_HEADINGS[2], "\n".join(questions)),
        (CASE_A_HEADINGS[3], _clean(answer.siguiente_paso)),
    ]
    return "\n\n".join(f"{heading}\n{body}" for heading, body in blocks)


CASE_B_HEADINGS = (
    "🔍 Hechos vs. interpretación",
    "🔄 Cambio de perspectiva y sesgo de respuesta",
    "🧭 Criterio y límite sano",
)


def render_case_b(answer: CaseBResponse) -> str:
    """Deterministic 3-block layout; the LLM only fills the fields."""
    blocks = [
        (
            CASE_B_HEADINGS[0],
            [("Hechos", answer.hechos), ("Interpretación", answer.interpretaciones)],
        ),
        (
            CASE_B_HEADINGS[1],
            [
                ("Perspectiva del otro", answer.perspectiva_otro),
                ("Tu sesgo de respuesta", answer.sesgo_respuesta),
            ],
        ),
        (
            CASE_B_HEADINGS[2],
            [
                ("Necesidad real", answer.necesidad_real),
                ("Respuesta serena", answer.respuesta_serena),
                ("Límite sano", answer.limite_sano),
            ],
        ),
    ]
    return "\n\n".join(
        heading + "\n" + "\n".join(f"{label}: {_clean(value)}" for label, value in lines)
        for heading, lines in blocks
    )


def onboarding_summary(profile: UserProfile | None, fronts: list[ActiveFront]) -> str:
    """Deterministic closing message of the interview (never sent to the LLM)."""
    role = _short(profile.role_context) if profile else _EMPTY
    priorities = _short(profile.life_priorities) if profile else _EMPTY
    style = _short(profile.cognitive_style) if profile else _EMPTY
    names = _short(", ".join(front.name for front in fronts)) if fronts else "ninguno registrado"
    return "\n".join(
        [
            "✅ ¡Listo! Esto es lo que he guardado:",
            f"• Rol y contexto: {role}",
            f"• Frentes activos: {names}",
            f"• Prioridades vitales: {priorities}",
            f"• Estilo cognitivo y afrontamiento: {style}",
            "",
            "Ya puedes contarme cualquier decisión o situación. Usa /perfil o /frentes para "
            "revisarlo y /ayuda para ver los comandos.",
        ]
    )


# ------------------------------------------------------------------- auditor (D5)
AUDIT_FALLBACK_REPLY = (
    "🤔 No he conseguido darte una respuesta que cumpla mis criterios de calidad. "
    "¿Puedes reformular tu mensaje o darme un poco más de contexto?"
)

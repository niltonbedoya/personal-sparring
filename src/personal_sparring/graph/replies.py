"""Deterministic user-facing replies (Spanish, the product language).

These never touch the LLM. Phase placeholders are replaced by later phases.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime

from personal_sparring.domain.models import (
    ActiveFront,
    ChronicleCategory,
    ChronicleProposal,
    FrontWeight,
    UserProfile,
)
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
    "/estado — repasar cómo va cada proyecto\n"
    "/resumen — resumen estructurado de lo que hemos hablado\n"
    "/memoria — lo que recuerdo de trabajo y de lo personal\n"
    "/pendientes — tus pendientes abiertos\n"
    "/hecho <código> — marcar un pendiente como hecho\n"
    "/olvidar <código> o /olvidar todo — borrar memoria\n"
    "/bitacora — proponer una entrada de bitácora\n"
    "/recordatorios — tus recordatorios pendientes\n"
    "/cancelar <código> — cancelar un recordatorio\n"
    "/saltar — saltar la entrevista inicial\n"
    "/ayuda — esta ayuda\n\n"
    "También puedes escribirme libremente sobre una decisión de trabajo o una situación "
    "personal."
)

# ----------------------------------------------------------------- reminders (D7, S9)
REMINDER_ASK_DATE = "⏰ ¿Cuándo quieres que te recuerde «{task}»? Dime el día y la hora."
REMINDER_ASK_TIME = "⏰ ¿A qué hora del {date} quieres que te recuerde «{task}»?"
REMINDER_PAST = (
    "⏰ El {when} ya ha pasado, así que no lo programo. Dime una fecha futura para «{task}»."
)
REMINDER_SCHEDULED = "✅ Recordatorio programado: «{task}», el {due}.\n🔔 Te aviso el {notify}."
REMINDER_REPHRASE_REPLY = (
    "⏰ No he entendido bien el recordatorio. ¿Me lo repites indicando qué, qué día y a qué hora?"
)
REMINDER_GIVEN_UP = "⏰ Dejo «{task}» sin programar. Cuando tengas la fecha, vuelve a pedírmelo."
REMINDER_DROPPED = "🗑️ Vale, no programo «{task}»."
REMINDER_SUPERSEDED = "🗑️ Dejo «{task}» sin programar y paso a tu nuevo recordatorio."
REMINDERS_EMPTY_REPLY = "⏰ No tienes recordatorios pendientes."
REMINDERS_LIST_HEADER = "⏰ Tus recordatorios pendientes:"
REMINDERS_LIST_ITEM = "• [{code}] «{task}» — {due} (aviso: {notify})"
REMINDERS_LIST_MORE = "… y {count} más"
REMINDERS_LIST_FOOTER = "Para cancelar uno: /cancelar <código> (por ejemplo /cancelar {code})"
REMINDER_CANCELLED = "🗑️ Recordatorio cancelado: «{task}»."
REMINDER_CANCEL_NOT_FOUND_REPLY = (
    "No encuentro ese recordatorio pendiente. Mira los números con /recordatorios."
)
REMINDER_CANCEL_USAGE_REPLY = (
    "Usa /cancelar <código> con el código entre corchetes que aparece en /recordatorios."
)
REMINDER_CANCEL_AMBIGUOUS_REPLY = (
    "Ese código coincide con varios recordatorios. Escribe el código completo de /recordatorios."
)
REMINDER_CANCEL_IN_FLIGHT_REPLY = (
    "⏳ Ese recordatorio ya se está enviando, así que no puedo cancelarlo."
)

NO_PROFILE_REPLY = (
    "Aún no tengo tu perfil. Puedes contármelo poco a poco o importarlo desde tu archivo Markdown."
)

NO_FRONTS_REPLY = "No tienes frentes activos registrados."

NOTHING_TO_SUMMARIZE_REPLY = (
    "📝 Todavía no hemos hablado de nada que pueda resumir. Cuéntame qué tienes entre "
    "manos y, cuando quieras cerrar el tema, escribe /resumen."
)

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
    lines += [f"• {front.name} — {_front_details(front)}" for front in ordered]
    return "\n".join(lines)


def _front_details(front: ActiveFront) -> str:
    parts = [f"peso: {_WEIGHT_LABELS[front.weight]}"]
    if front.status:
        parts.append(f"estado: {_short(front.status)}")
    if front.next_milestone:
        parts.append(f"próximo hito: {_short(front.next_milestone)}")
    return " · ".join(parts)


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


# ------------------------------------------------------------------ chronicle (D6, S8)
CHRONICLE_NOT_ENOUGH_REPLY = (
    "📓 Todavía no hay conversación suficiente para proponer una entrada de bitácora. "
    "Cuéntame primero la decisión o la situación y luego usa /bitacora."
)
CHRONICLE_DRAFT_FAILED_REPLY = (
    "📓 Lo siento, no he podido redactar la propuesta de bitácora ahora mismo. "
    "No se ha guardado nada; inténtalo de nuevo con /bitacora en unos minutos."
)
CHRONICLE_SAVED_REPLY = "✅ Entrada guardada en tu bitácora."
CHRONICLE_DISCARDED_REPLY = "🗑️ Propuesta descartada. No se ha guardado nada en tu bitácora."
CHRONICLE_ALREADY_SAVED_REPLY = "ℹ️ Esa propuesta ya estaba guardada en tu bitácora."
CHRONICLE_ALREADY_DISCARDED_REPLY = "ℹ️ Esa propuesta ya estaba descartada. No se ha guardado nada."
CHRONICLE_NOT_FOUND_REPLY = "⚠️ Propuesta de bitácora no encontrada. No he cambiado nada."
CHRONICLE_NO_PENDING_REPLY = (
    "ℹ️ No tienes ninguna propuesta de bitácora pendiente. Usa /bitacora para crear una."
)
CHRONICLE_SAVE_BUTTON = "Guardar"
CHRONICLE_DISCARD_BUTTON = "Descartar"
# Appended (after audit) to an approved reply when the classifier saw the topic closed;
# stripped again before the reply is replayed as history (`context.recent_history`).
TOPIC_SUGGESTION_SEPARATOR = "\n\n"
TOPIC_CLOSED_SUGGESTION = (
    "📓 Si quieres conservar lo que hemos concluido, usa /bitacora y te propongo una "
    "entrada para que la revises."
)

_CATEGORY_LABELS = {
    ChronicleCategory.KEY_DECISIONS: "Decisiones clave",
    ChronicleCategory.PEOPLE_DYNAMICS: "Personas y dinámicas",
}


def render_chronicle_proposal(proposal: ChronicleProposal) -> str:
    """Plain-text rendering of a pending proposal (sent without parse_mode)."""
    lines = [
        "📓 Propuesta de bitácora (pendiente de tu aprobación)",
        "",
        f"• Categoría: {_CATEGORY_LABELS[proposal.category]}",
        f"• Fecha: {proposal.period}",
    ]
    if proposal.person:
        lines.append(f"• Persona: {proposal.person.strip()}")
    lines += [
        f"• Título: {proposal.title.strip()}",
        f"• Resumen objetivo: {proposal.summary.strip() or _EMPTY}",
        f"• Aprendizaje: {proposal.learning.strip() or _EMPTY}",
        f"• Criterio aplicable: {proposal.criterion.strip() or _EMPTY}",
        "",
        f"No se guarda nada sin tu aprobación: pulsa {CHRONICLE_SAVE_BUTTON} o "
        f"{CHRONICLE_DISCARD_BUTTON} (o responde «guardar» / «descartar»).",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------ profile update (D6)
NO_PROFILE_CHANGES_REPLY = (
    "🧠 No he detectado cambios en tus frentes. Si quieres cambiar alguno, dime cuál y "
    "qué cambia (peso, estado, próximo hito) o si lo das por cerrado. Usa /frentes para "
    "verlos."
)
FRONT_ADDED = "Nuevo frente"
FRONT_CHANGED = "Actualizado"
FRONT_RELEASED = "Liberado"


def front_changes_summary(
    applied: list[tuple[str, ActiveFront]], all_fronts: list[ActiveFront] | None = None
) -> str:
    """Deterministic summary of the front changes actually applied (never LLM text).

    When a front was added while others are still in development (`all_fronts`), it asks
    whether one of those was finished first (S16)."""
    lines = ["🧠 He anotado estos cambios en tus frentes:"]
    lines += [f"• {label}: {front.name} — {_front_details(front)}" for label, front in applied]
    added = [front for label, front in applied if label == FRONT_ADDED]
    added_ids = {front.id for front in added}
    pending = [f for f in in_development(all_fronts or []) if f.id not in added_ids]
    if added and pending:
        lines += ["", new_front_question([f.name for f in added], pending)]
    lines += ["", "Usa /frentes para verlos todos."]
    return "\n".join(lines)


# ------------------------------------------------------- input types (Phase 9, S2/S5)
UNSUPPORTED_MESSAGE_REPLY = "Por ahora entiendo mensajes de texto y notas de voz."
VOICE_NOT_UNDERSTOOD_REPLY = "No pude entender el audio, ¿me lo repites o lo escribes?"
VOICE_UNAVAILABLE_REPLY = (
    "🎙️ Las notas de voz no están disponibles ahora mismo. ¿Me lo escribes, por favor?"
)
VOICE_ECHO_MAX_CHARS = 200


def voice_too_long_reply(max_seconds: int) -> str:
    if max_seconds % 60 == 0:
        minutes = max_seconds // 60
        limit = f"{minutes} minuto" + ("" if minutes == 1 else "s")
    else:
        limit = f"{max_seconds} segundos"
    return (
        f"🎙️ La nota de voz es demasiado larga (máximo {limit}). "
        "¿Me la mandas más corta o me lo escribes?"
    )


def voice_echo(transcript: str) -> str:
    """Short echo of what was understood, prepended to the reply of a voice turn."""
    excerpt = transcript[:VOICE_ECHO_MAX_CHARS]
    if len(transcript) > VOICE_ECHO_MAX_CHARS:
        excerpt = excerpt.rstrip() + "…"
    return f"🎙️ Te entendí: «{excerpt}»"


VOICE_BUSY_REPLY = "Tengo varias notas de voz en cola; dame un momento y vuelve a enviarla."


# ------------------------------------------------------------- project status (S16)
# A front whose status says it already works counts as an achievement, not as load.
# Whole words only, and never right after a negation ("no terminado", "not live").
_RUNNING = re.compile(
    r"(?<!\bno )(?<!\bsin )(?<!\bnot )\b(?:produccion|funcionando|en uso|operativ\w*"
    r"|terminad\w*|lanzad\w*|publicad\w*|completad\w*|finalizad\w*|production|live"
    r"|launched|done)\b"
)
STALE_STATUS_DAYS = 14
IN_DEVELOPMENT_LIMIT = 3

NO_FRONTS_STATUS_REPLY = (
    "📋 Aún no tengo ningún proyecto registrado. Cuéntame en qué estás trabajando y cómo "
    "va cada cosa (en producción, en desarrollo, pausado, idea…) y lo anoto."
)
STATUS_CHECK_FOOTER = (
    "Cuéntame en un mensaje cómo va cada uno (en producción, en desarrollo, pausado, "
    "terminado…) y lo actualizo. Los marcados con ❓ son los que no sé cómo van."
)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def fold_title(text: str) -> str:
    """Comparable form of a memory title (case, accents and spacing ignored)."""
    return " ".join(_fold(text).split())


def is_running(front: ActiveFront) -> bool:
    """The status says the front already works (in production, in use, finished...)."""
    return bool(_RUNNING.search(" ".join(_fold(front.status).split())))


def in_development(fronts: list[ActiveFront]) -> list[ActiveFront]:
    """Fronts still open: not released and not already working."""
    return [f for f in fronts if f.weight != FrontWeight.RELEASED and not is_running(f)]


def _age_days(front: ActiveFront, now: datetime) -> int:
    updated = front.updated_at
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=UTC)
    return max(0, (now - updated).days)


def needs_status(front: ActiveFront, now: datetime) -> bool:
    """Unknown or stale status: the sparring should ask instead of assuming."""
    return (
        not front.status.strip()
        or front.weight == FrontWeight.UNKNOWN
        or _age_days(front, now) > STALE_STATUS_DAYS
    )


def status_check_reply(fronts: list[ActiveFront], *, now: datetime) -> str:
    """`/estado`: every open front with what is known of it, asking for an update."""
    open_fronts = [f for f in fronts if f.weight != FrontWeight.RELEASED]
    if not open_fronts:
        return NO_FRONTS_STATUS_REPLY
    ordered = sorted(open_fronts, key=lambda f: (_WEIGHT_ORDER.index(f.weight), f.name_key))
    lines = ["📋 Repasemos tus proyectos:"]
    for front in ordered:
        mark = "❓" if needs_status(front, now) else "✅" if is_running(front) else "🔧"
        status = _short(front.status) if front.status.strip() else "sin estado"
        age = _age_days(front, now)
        when = "hoy" if age == 0 else f"hace {age} día" + ("s" if age != 1 else "")
        lines.append(f"{mark} {front.name} — {status} (actualizado {when})")
    lines += ["", STATUS_CHECK_FOOTER]
    return "\n".join(lines)


def new_front_question(added: list[str], open_fronts: list[ActiveFront]) -> str:
    """Asked when a front is added while others are still in development."""
    names = ", ".join(f.name for f in open_fronts[:IN_DEVELOPMENT_LIMIT])
    more = len(open_fronts) - IN_DEVELOPMENT_LIMIT
    if more > 0:
        names += f" y {more} más"
    new = ", ".join(f"«{name}»" for name in added)
    return (
        f"🤔 Antes de lanzarte con {new}: ¿has terminado o puesto en marcha alguno de "
        f"estos? {names}. Si alguno ya funciona, dímelo y lo marco como en producción."
    )


# --------------------------------------------------------------- structured memory (S18)
MEMORY_CODE_CHARS = 6
MEMORY_SECTION_LIMIT = 6
MEMORY_TITLE_MAX_CHARS = 80

MEMORY_EMPTY_REPLY = (
    "🧠 Todavía no he guardado nada de nuestras conversaciones. Cada pocos mensajes apunto "
    "los temas, decisiones y pendientes, separando trabajo y vida personal."
)
PENDING_EMPTY_REPLY = "✅ No tienes pendientes abiertos."
MEMORY_FOOTER = (
    "/hecho <código> marca un pendiente como hecho · /olvidar <código> borra un elemento · "
    "/olvidar todo borra toda la memoria"
)
PENDING_DONE_USAGE_REPLY = (
    "Usa /hecho <código> con el código entre corchetes que aparece en /pendientes."
)
MEMORY_FORGET_USAGE_REPLY = (
    "Usa /olvidar <código> para borrar un elemento de /memoria, o /olvidar todo para "
    "borrar toda la memoria (tu perfil, frentes y bitácora no se tocan)."
)
MEMORY_NOT_FOUND_REPLY = "No encuentro ese elemento. Mira los códigos con /memoria o /pendientes."
MEMORY_AMBIGUOUS_REPLY = (
    "Ese código coincide con varios elementos. Escribe el código completo de /memoria."
)
PENDING_NOT_OPEN_REPLY = "Ese elemento no es un pendiente abierto."
PENDING_DONE_REPLY = "✅ Hecho: «{title}». ¡Uno menos!"
MEMORY_FORGOTTEN_REPLY = "🗑️ Olvidado: «{title}»."
MEMORY_ALL_FORGOTTEN_REPLY = (
    "🗑️ He olvidado {count} elementos de memoria. Tu perfil, frentes y bitácora siguen igual."
)

_DOMAIN_HEADINGS = {"laboral": "💼 Trabajo", "personal": "🧡 Personal"}
_KIND_SECTIONS = (("pendiente", "Pendientes"), ("decision", "Decisiones"), ("tema", "Temas"))


def memory_code(item_id: str) -> str:
    return item_id[:MEMORY_CODE_CHARS]


def _memory_line(item, front_names: dict[str, str], titles: dict[str, str]) -> str:
    title = item.title.strip()
    if len(title) > MEMORY_TITLE_MAX_CHARS:
        title = title[: MEMORY_TITLE_MAX_CHARS - 1] + "…"
    extras = []
    if item.front_id and item.front_id in front_names:
        extras.append(front_names[item.front_id])
    if item.person:
        extras.append(item.person)
    line = f"• [{memory_code(item.id)}] {title}"
    if extras:
        line += f" ({', '.join(extras)})"
    if item.related_id and item.related_id in titles:
        line += f" ↔ {titles[item.related_id]}"
    return line


def memory_list_reply(items: list, fronts: list[ActiveFront], pending_only: bool = False) -> str:
    """Deterministic `/memoria` (or `/pendientes`) listing, work and personal apart.

    `items` are the user's memory items, newest first; done pending items are not shown.
    """
    visible = [i for i in items if not (i.kind == "pendiente" and i.status == "hecho")]
    if pending_only:
        visible = [i for i in visible if i.kind == "pendiente"]
    if not visible:
        return PENDING_EMPTY_REPLY if pending_only else MEMORY_EMPTY_REPLY
    front_names = {front.id: front.name for front in fronts}
    titles = {item.id: item.title for item in items}
    lines = ["📌 Tus pendientes" if pending_only else "🧠 Lo que recuerdo"]
    for domain, heading in _DOMAIN_HEADINGS.items():
        mine = [i for i in visible if i.domain == domain]
        if not mine:
            continue
        lines += ["", heading]
        for kind, label in _KIND_SECTIONS:
            section = [i for i in mine if i.kind == kind][:MEMORY_SECTION_LIMIT]
            if not section:
                continue
            if not pending_only:
                lines.append(f"{label}:")
            lines += [_memory_line(i, front_names, titles) for i in section]
    lines += ["", MEMORY_FOOTER]
    return "\n".join(lines)

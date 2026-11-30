"""Parse a Markdown profile (Spanish or English headings) and import it into SQLite.

Expected structure (see `docs/perfil_ejemplo.template.md`):
- `# <title> — <NAME>`
- `## MODULE 1 / MÓDULO 1` with `### 1.1` roles, `### 1.2` active fronts, `### 1.3` biases
- `## MODULE 2 / MÓDULO 2` with `### 2.1` core values, `### 2.2` relational dynamics
- `## MODULE 3 / MÓDULO 3` with a decisions log and a people/dynamics log

Sections are detected by their numbers (language-agnostic) and, in module 3, by keywords.
Template placeholders (`<...>`) are ignored. Importing is an explicit user action, so the
imported chronicle entries count as user-approved (source="import").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field
from sqlmodel import Session

from personal_sparring.domain.models import ChronicleCategory, ConversationState, FrontWeight
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory


class ParsedFront(BaseModel):
    name: str
    status: str = ""
    weight: FrontWeight = FrontWeight.UNKNOWN
    next_milestone: str = ""
    notes: str = ""


class ParsedChronicle(BaseModel):
    category: ChronicleCategory
    period: str = ""
    title: str
    summary: str = ""
    criterion: str = ""
    person: str | None = None


class ParsedProfile(BaseModel):
    display_name: str = ""
    role_context: str = ""
    fronts: list[ParsedFront] = Field(default_factory=list)
    professional_biases: list[str] = Field(default_factory=list)
    life_priorities: str = ""
    relational_dynamics: str = ""
    cognitive_style: str = ""
    chronicle: list[ParsedChronicle] = Field(default_factory=list)


_BULLET = re.compile(r"^\s*[-*]\s+\*\*(?P<label>.+?)\*\*\s*(?P<value>.*)$")
_FRONT_ITEM = re.compile(r"^\s*\d+\.\s+\*\*(?P<name>.+?)\*\*")
_CHRONICLE = re.compile(
    r"^\s*[-*]\s+\*\*\[(?P<period>[^\]]*)\]\s*-?\s*(?P<title>.+?)\*\*\s*(?P<body>.*)$"
)
_CRITERION_SPLIT = re.compile(r"\*(?:criterio|criterion)[^*]*:\*", re.I)
_SUBSECTION = re.compile(r"^###\s+(?P<major>\d)\.(?P<minor>\d)")
_MODULE = re.compile(r"^##\s+\D*?(?P<num>\d)")
_PERIOD = re.compile(r"^\d{4}-\d{2}$")
_COGNITIVE_LABEL = re.compile(r"estilo cognitivo|cognitive style|afrontamiento|coping", re.I)

_STATUS_LABELS = ("estado", "status")
_WEIGHT_LABELS = ("peso", "weight")
_MILESTONE_LABELS = ("hito", "milestone", "next milestone")

_WEIGHTS = {
    "alto": FrontWeight.HIGH,
    "alta": FrontWeight.HIGH,
    "high": FrontWeight.HIGH,
    "medio": FrontWeight.MEDIUM,
    "media": FrontWeight.MEDIUM,
    "medium": FrontWeight.MEDIUM,
    "bajo": FrontWeight.LOW,
    "baja": FrontWeight.LOW,
    "low": FrontWeight.LOW,
    "liberado": FrontWeight.RELEASED,
    "liberada": FrontWeight.RELEASED,
    "released": FrontWeight.RELEASED,
}


def _clean_label(label: str) -> str:
    return label.strip().rstrip(":").strip()


def _clean_value(value: str) -> str:
    return value.strip().lstrip(":").strip().replace("**", "")


def _is_placeholder(value: str) -> bool:
    stripped = value.strip()
    return not stripped or (stripped.startswith("<") and stripped.endswith(">"))


def _parse_weight(value: str) -> FrontWeight:
    words = re.findall(r"[a-záéíóúñ]+", value.casefold())
    return _WEIGHTS.get(words[0], FrontWeight.UNKNOWN) if words else FrontWeight.UNKNOWN


def _text_block(lines: list[str]) -> str:
    kept = []
    for line in lines:
        if line.strip().startswith(">") or set(line.strip()) <= {"-"}:
            continue
        bullet = _BULLET.match(line)
        if bullet and _is_placeholder(_clean_value(bullet.group("value"))):
            continue
        kept.append(line.rstrip())
    return "\n".join(kept).strip()


def _split_sections(text: str) -> tuple[str, dict[str, list[str]]]:
    display_name = ""
    sections: dict[str, list[str]] = {}
    module: int | None = None
    key: str | None = None
    for line in text.splitlines():
        if line.startswith("# ") and not display_name:
            parts = re.split(r"\s[—–]\s", line[2:])
            candidate = parts[-1].strip() if len(parts) > 1 else ""
            display_name = "" if _is_placeholder(candidate) else candidate
            continue
        if line.startswith("## "):
            match = _MODULE.match(line)
            module = int(match.group("num")) if match else None
            key = None
            continue
        if line.startswith("### "):
            sub = _SUBSECTION.match(line)
            lowered = line.casefold()
            if sub:
                key = f"{sub.group('major')}.{sub.group('minor')}"
            elif module == 3 and "decisi" in lowered:
                key = "decisions"
            elif module == 3 and ("person" in lowered or "people" in lowered):
                key = "people"
            else:
                key = None
            continue
        if key:
            sections.setdefault(key, []).append(line)
    return display_name, sections


def _parse_fronts(lines: list[str]) -> list[ParsedFront]:
    fronts: list[ParsedFront] = []
    current: ParsedFront | None = None
    notes: list[str] = []

    def flush() -> None:
        if current is not None:
            current.notes = "\n".join(notes).strip()
            fronts.append(current)

    for line in lines:
        item = _FRONT_ITEM.match(line)
        if item:
            flush()
            notes = []
            name = _clean_label(item.group("name"))
            current = None if _is_placeholder(name) else ParsedFront(name=name)
            continue
        if current is None or not line.strip():
            continue
        bullet = _BULLET.match(line)
        if bullet:
            label = _clean_label(bullet.group("label")).casefold()
            value = _clean_value(bullet.group("value"))
            if _is_placeholder(value):
                continue
            if label in _STATUS_LABELS:
                current.status = value
                continue
            if label in _WEIGHT_LABELS:
                current.weight = _parse_weight(value)
                continue
            if any(label.startswith(m) for m in _MILESTONE_LABELS):
                current.next_milestone = value
                continue
        notes.append(line.strip())
    flush()
    return fronts


def _parse_labeled_bullets(lines: list[str]) -> list[tuple[str, str]]:
    result = []
    for line in lines:
        bullet = _BULLET.match(line)
        if not bullet:
            continue
        label = _clean_label(bullet.group("label"))
        value = _clean_value(bullet.group("value"))
        if _is_placeholder(label) or _is_placeholder(value):
            continue
        result.append((label, value))
    return result


def _parse_chronicle(lines: list[str], category: ChronicleCategory) -> list[ParsedChronicle]:
    entries = []
    for line in lines:
        match = _CHRONICLE.match(line)
        if not match:
            continue
        title = _clean_label(match.group("title"))
        if _is_placeholder(title):
            continue
        body = match.group("body").strip().lstrip(":").strip()
        parts = _CRITERION_SPLIT.split(body, maxsplit=1)
        period = match.group("period").strip()
        entries.append(
            ParsedChronicle(
                category=category,
                period=period if _PERIOD.match(period) else "",
                title=title,
                summary=parts[0].strip(),
                criterion=parts[1].strip() if len(parts) > 1 else "",
                person=title if category == ChronicleCategory.PEOPLE_DYNAMICS else None,
            )
        )
    return entries


def parse_profile_markdown(text: str) -> ParsedProfile:
    display_name, sections = _split_sections(text.lstrip("﻿"))
    dynamics = sections.get("2.2", [])
    cognitive = next(
        (
            value
            for label, value in _parse_labeled_bullets(dynamics)
            if _COGNITIVE_LABEL.search(label)
        ),
        "",
    )
    return ParsedProfile(
        display_name=display_name,
        role_context=_text_block(sections.get("1.1", [])),
        fronts=_parse_fronts(sections.get("1.2", [])),
        professional_biases=[
            f"{label}: {value}" for label, value in _parse_labeled_bullets(sections.get("1.3", []))
        ],
        life_priorities=_text_block(sections.get("2.1", [])),
        relational_dynamics=_text_block(dynamics),
        cognitive_style=cognitive,
        chronicle=_parse_chronicle(sections.get("decisions", []), ChronicleCategory.KEY_DECISIONS)
        + _parse_chronicle(sections.get("people", []), ChronicleCategory.PEOPLE_DYNAMICS),
    )


@dataclass(frozen=True)
class ImportSummary:
    user_id: str
    fronts: int
    biases: int
    chronicle_entries: int


def import_profile(
    session: Session,
    *,
    chat_id: int,
    parsed: ParsedProfile,
    timezone: str,
    replace: bool = False,
) -> ImportSummary:
    directory = UserDirectory(session)
    user = directory.get_by_chat_id(chat_id) or directory.create_for_chat(
        chat_id, display_name=parsed.display_name, timezone=timezone
    )
    repo = TenantRepository(session, user.id, autocommit=False)
    try:
        created = _apply_import(repo, parsed, replace=replace)
        session.commit()
    except Exception:
        session.rollback()
        raise
    return ImportSummary(
        user_id=user.id,
        fronts=len(parsed.fronts),
        biases=len(parsed.professional_biases),
        chronicle_entries=created,
    )


def _apply_import(repo: TenantRepository, parsed: ParsedProfile, *, replace: bool) -> int:
    """All writes of one import; the caller owns the transaction."""
    if parsed.display_name:
        repo.rename(parsed.display_name)
    if replace:
        repo.delete_fronts()
        repo.delete_imported_chronicle()

    repo.upsert_profile(
        role_context=parsed.role_context,
        professional_biases=parsed.professional_biases,
        life_priorities=parsed.life_priorities,
        relational_dynamics=parsed.relational_dynamics,
        cognitive_style=parsed.cognitive_style,
    )
    for front in parsed.fronts:
        repo.upsert_front(
            front.name,
            status=front.status,
            weight=front.weight,
            next_milestone=front.next_milestone,
            notes=front.notes,
        )

    existing = {
        (e.category, e.period, e.title) for e in repo.list_chronicle() if e.source == "import"
    }
    created = 0
    for entry in parsed.chronicle:
        if (entry.category, entry.period, entry.title) in existing:
            continue
        repo.import_chronicle_entry(
            category=entry.category,
            title=entry.title,
            summary=entry.summary,
            criterion=entry.criterion,
            person=entry.person,
            period=entry.period,
        )
        existing.add((entry.category, entry.period, entry.title))
        created += 1

    repo.set_state(ConversationState.ACTIVE)
    return created

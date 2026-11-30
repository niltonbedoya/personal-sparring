"""Markdown profile importer: bilingual parsing, idempotent import, privacy-safe CLI."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts import import_markdown_profile

from personal_sparring.domain.models import ChronicleCategory, ConversationState, FrontWeight
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from personal_sparring.profile_import import import_profile, parse_profile_markdown

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "perfil_sintetico_es.md"
TEMPLATE = ROOT / "docs" / "perfil_ejemplo.template.md"

ENGLISH_PROFILE = """# PROFILE AND DECISION COMPASS — SAM

## MODULE 1: PROFESSIONAL SPHERE AND ACTIVE FRONTS

### 1.1 Roles and Positioning

  - **Current role:** Nurse on night shifts.

### 1.2 Active Fronts and Status (updated 2030-01)

1.  **Open a bakery:**
      - **Status:** active
      - **Next milestone:** sign the lease in March
      - **Weight:** High

### 1.3 Professional Biases to Watch

  - **Over-commitment:** says yes to extra shifts.

## MODULE 2: PERSONAL, FAMILY AND RELATIONAL SPHERE

### 2.1 Core Life and Non-Negotiable Values

  - **Real priority:** health.

### 2.2 Relational Dynamics and Sensitive Points

  - **Cognitive style / habitual coping bias:** impulsive replies.

## MODULE 3: DECISION AND RELATIONSHIP CHRONICLE (EVOLVING MEMORY)

### Key Decisions Log

  - **[2030-01] Stop night shifts:** Health first. *Criterion:* Sleep is non-negotiable.

### People and Dynamics Log (Arguments / Agreements / Boundaries)

  - **[2030-01] - Landlord:** Rent dispute settled. *Criterion:* Always in writing.
"""


@pytest.fixture
def parsed_es():
    return parse_profile_markdown(FIXTURE.read_text(encoding="utf-8"))


def test_spanish_profile_display_name(parsed_es):
    assert parsed_es.display_name == "LAURA"


def test_spanish_fronts_with_weights_status_and_milestone(parsed_es):
    fronts = {f.name: f for f in parsed_es.fronts}
    assert list(fronts) == [
        "Reforma Casa Azul",
        "Tienda online de láminas",
        "Curso de acuarela",
        "Podcast de diseño",
    ]
    assert fronts["Reforma Casa Azul"].weight == FrontWeight.HIGH
    assert fronts["Reforma Casa Azul"].status == "Foco principal de construcción activa."
    assert fronts["Reforma Casa Azul"].next_milestone == "Entrega de planos el 15 de febrero."
    assert fronts["Tienda online de láminas"].weight == FrontWeight.LOW
    assert fronts["Curso de acuarela"].weight == FrontWeight.RELEASED
    assert fronts["Podcast de diseño"].weight == FrontWeight.UNKNOWN


def test_spanish_biases_and_text_sections(parsed_es):
    assert parsed_es.professional_biases == [
        "Perfeccionismo en planos: Retrasa entregas por pulir detalles invisibles.",
        "Decir sí a todo: Acepta encargos pequeños que rompen el foco.",
    ]
    assert "Arquitecta de interiores" in parsed_es.role_context
    assert "ocho horas" in parsed_es.life_priorities
    assert "Discusiones recurrentes por dinero" in parsed_es.relational_dynamics
    assert parsed_es.cognitive_style == "Evitativa: pospone conversaciones incómodas."


def test_spanish_chronicle_categories_and_criteria(parsed_es):
    decisions = [c for c in parsed_es.chronicle if c.category == ChronicleCategory.KEY_DECISIONS]
    people = [c for c in parsed_es.chronicle if c.category == ChronicleCategory.PEOPLE_DYNAMICS]
    assert [d.title for d in decisions] == ["Cerrar la tienda online temporalmente"]
    assert decisions[0].period == "2030-01"
    assert decisions[0].summary == "Las ventas no cubren el tiempo invertido."
    assert decisions[0].criterion == "No reabrir sin validar demanda."
    assert [p.title for p in people] == ["Hermano y préstamos", "Socia del estudio"]
    assert people[0].person == "Hermano y préstamos"
    assert people[1].period == ""
    assert people[1].criterion == ""


def test_english_profile_is_parsed_with_same_structure():
    parsed = parse_profile_markdown(ENGLISH_PROFILE)
    assert parsed.display_name == "SAM"
    assert [f.name for f in parsed.fronts] == ["Open a bakery"]
    assert parsed.fronts[0].weight == FrontWeight.HIGH
    assert parsed.fronts[0].next_milestone == "sign the lease in March"
    assert parsed.cognitive_style == "impulsive replies."
    assert [c.criterion for c in parsed.chronicle] == [
        "Sleep is non-negotiable.",
        "Always in writing.",
    ]


def test_empty_template_yields_no_data():
    parsed = parse_profile_markdown(TEMPLATE.read_text(encoding="utf-8"))
    assert parsed.display_name == ""
    assert parsed.fronts == []
    assert parsed.chronicle == []
    assert parsed.professional_biases == []


def test_import_creates_active_user_with_profile(session, parsed_es):
    summary = import_profile(session, chat_id=555, parsed=parsed_es, timezone="Europe/Madrid")
    user = UserDirectory(session).get_by_chat_id(555)
    repo = TenantRepository(session, user.id)
    assert user.state == ConversationState.ACTIVE
    assert user.display_name == "LAURA"
    assert len(repo.list_fronts()) == 4
    assert repo.get_profile().cognitive_style.startswith("Evitativa")
    assert len(repo.list_chronicle()) == 3
    assert all(e.source == "import" for e in repo.list_chronicle())
    assert summary.fronts == 4
    assert summary.chronicle_entries == 3


def test_reimport_is_idempotent(session, parsed_es):
    import_profile(session, chat_id=555, parsed=parsed_es, timezone="Europe/Madrid")
    second = import_profile(session, chat_id=555, parsed=parsed_es, timezone="Europe/Madrid")
    user = UserDirectory(session).get_by_chat_id(555)
    repo = TenantRepository(session, user.id)
    assert len(repo.list_fronts()) == 4
    assert len(repo.list_chronicle()) == 3
    assert second.chronicle_entries == 0


def test_replace_removes_fronts_missing_from_new_file(session, parsed_es):
    import_profile(session, chat_id=555, parsed=parsed_es, timezone="Europe/Madrid")
    smaller = parse_profile_markdown(ENGLISH_PROFILE)
    import_profile(session, chat_id=555, parsed=smaller, timezone="Europe/Madrid", replace=True)
    user = UserDirectory(session).get_by_chat_id(555)
    repo = TenantRepository(session, user.id)
    assert [f.name for f in repo.list_fronts()] == ["Open a bakery"]
    assert len(repo.list_chronicle()) == 2


def test_cli_imports_and_prints_only_counts(tmp_path, capsys):
    db_url = f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"
    code = import_markdown_profile.main(
        ["--file", str(FIXTURE), "--chat-id", "777", "--database-url", db_url]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "fronts=4" in out
    assert "chronicle_entries=3" in out
    assert "Casa Azul" not in out
    assert "LAURA" not in out


def test_cli_dry_run_writes_nothing(tmp_path, capsys):
    db_path = tmp_path / "dry.db"
    code = import_markdown_profile.main(
        [
            "--file",
            str(FIXTURE),
            "--chat-id",
            "777",
            "--database-url",
            f"sqlite:///{db_path.as_posix()}",
            "--dry-run",
        ]
    )
    assert code == 0
    assert not db_path.exists()
    assert "dry-run" in capsys.readouterr().out


def test_cli_missing_file_fails_cleanly(tmp_path, capsys):
    code = import_markdown_profile.main(
        ["--file", str(tmp_path / "nope.md"), "--chat-id", "1", "--database-url", "sqlite://"]
    )
    assert code == 2
    assert "not found" in capsys.readouterr().err


def test_bom_encoded_file_keeps_display_name(tmp_path, capsys):
    bom_file = tmp_path / "bom.md"
    bom_file.write_bytes(b"\xef\xbb\xbf" + FIXTURE.read_bytes())
    assert parse_profile_markdown(bom_file.read_text(encoding="utf-8")).display_name == "LAURA"
    db_url = f"sqlite:///{(tmp_path / 'bom.db').as_posix()}"
    assert (
        import_markdown_profile.main(
            ["--file", str(bom_file), "--chat-id", "8", "--database-url", db_url]
        )
        == 0
    )


def test_duplicate_chronicle_lines_in_one_file_are_imported_once(session):
    text = (
        ENGLISH_PROFILE
        + "\n  - **[2030-01] - Landlord:** Rent dispute settled. *Criterion:* Always in writing.\n"
    )
    parsed = parse_profile_markdown(text)
    import_profile(session, chat_id=909, parsed=parsed, timezone="Europe/Madrid")
    user = UserDirectory(session).get_by_chat_id(909)
    people = [e for e in TenantRepository(session, user.id).list_chronicle() if e.person]
    assert len(people) == 1


def test_failed_replace_import_rolls_back_everything(session, parsed_es, monkeypatch):
    import_profile(session, chat_id=555, parsed=parsed_es, timezone="Europe/Madrid")
    user_id = UserDirectory(session).get_by_chat_id(555).id

    def explode(self, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(TenantRepository, "import_chronicle_entry", explode)
    with pytest.raises(RuntimeError):
        import_profile(
            session,
            chat_id=555,
            parsed=parse_profile_markdown(ENGLISH_PROFILE),
            timezone="Europe/Madrid",
            replace=True,
        )
    session.expire_all()
    repo = TenantRepository(session, user_id)
    assert len(repo.list_fronts()) == 4
    assert len(repo.list_chronicle()) == 3


def test_cli_reads_profile_from_stdin(tmp_path, capsys, monkeypatch):
    import io

    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(FIXTURE.read_bytes()), "utf-8"))
    db_url = f"sqlite:///{(tmp_path / 'stdin.db').as_posix()}"
    code = import_markdown_profile.main(
        ["--file", "-", "--chat-id", "12", "--database-url", db_url]
    )
    assert code == 0
    assert "fronts=4" in capsys.readouterr().out

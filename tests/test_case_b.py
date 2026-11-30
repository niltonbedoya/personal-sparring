"""S7 / D3: Case B (personal conflicts) in 3 deterministic blocks, and general mode."""

from __future__ import annotations

import pytest
from sqlmodel import Session

from personal_sparring.domain.models import ChronicleCategory
from tests.graph_support import approved, case_b, intent, node_events, prompt

HEADINGS = (
    "🔍 Hechos vs. interpretación",
    "🔄 Cambio de perspectiva y sesgo de respuesta",
    "🧭 Criterio y límite sano",
)


def block(reply: str, index: int) -> list[str]:
    body = reply.split(HEADINGS[index], 1)[1]
    if index + 1 < len(HEADINGS):
        body = body.split(HEADINGS[index + 1], 1)[0]
    return body.strip().splitlines()


def personal_turn(make, payload: str | None = None, seed=None):
    h = make(
        {"intent": [intent("personal")], "personal": [payload or case_b()], "auditor": [approved()]}
    )
    user_id = h.user()
    if seed:
        with Session(h.engine) as session:
            seed(h.repo(session, user_id))
    return h, h.turn(user_id, "Mi hermano no vino a la cena")


def test_personal_intent_renders_the_three_case_b_blocks_in_order(make):
    _h, out = personal_turn(make)
    positions = [out.reply.index(heading) for heading in HEADINGS]
    assert positions == sorted(positions)
    assert out.reply.startswith(HEADINGS[0])
    assert out.node == "personal" and out.llm_generated is True


def test_case_b_blocks_carry_every_field(make):
    _h, out = personal_turn(make)
    assert block(out.reply, 0) == [
        "Hechos: Tu hermano no vino a la cena.",
        "Interpretación: Crees que no le importas.",
    ]
    assert block(out.reply, 1) == [
        "Perspectiva del otro: Quizá tuvo un imprevisto.",
        "Tu sesgo de respuesta: Tiendes a callar y acumular.",
    ]
    assert block(out.reply, 2) == [
        "Necesidad real: Sentirte tenido en cuenta.",
        "Respuesta serena: Pregúntale qué pasó, sin reproche.",
        "Límite sano: Avisar con antelación si no viene.",
    ]


def test_case_b_uses_structured_output_with_purpose_personal(make):
    h, _out = personal_turn(make)
    assert h.llm.purposes()[:2] == ["intent", "personal"]
    call = h.llm.calls[1]
    assert call.messages[-2].content == "<user_input>\nMi hermano no vino a la cena\n</user_input>"
    for field in ("hechos", "sesgo_respuesta", "limite_sano"):
        assert field in call.messages[-1].content
    system = call.messages[0].content
    for expected in ("facts", "interpretation", "coping", "people_dynamics", "boundary"):
        assert expected in system


def test_case_b_crosses_prior_people_dynamics_entries(make):
    def seed(repo):
        repo.upsert_profile(cognitive_style="COG-MARK")
        repo.import_chronicle_entry(
            category=ChronicleCategory.PEOPLE_DYNAMICS,
            title="Cenas familiares",
            summary="SUMMARY-MARK",
            criterion="CRITERION-MARK",
            person="Hermano",
        )

    h, _out = personal_turn(make, seed=seed)
    text = prompt(h.llm.calls[1])
    for expected in ("COG-MARK", "SUMMARY-MARK", "CRITERION-MARK", "Hermano"):
        assert expected in text


@pytest.mark.parametrize(
    "intent_responder",
    [[intent("general")], [intent("personal", confidence=0.2)], ["garbage", "more garbage"]],
    ids=["general", "low-confidence", "invalid-output"],
)
def test_general_mode_is_a_short_free_reply_that_is_still_audited(
    make, graph_logs, intent_responder
):
    h = make({"intent": intent_responder, "personal": ["Respuesta breve"], "auditor": [approved()]})
    out = h.turn(h.user(), "hola, ¿qué tal?")
    assert out.reply == "Respuesta breve"
    personal = [c for c in h.llm.calls if c.purpose == "personal"]
    assert len(personal) == 1
    # Free reply: no JSON schema instruction after the fenced message.
    assert personal[0].messages[-1].content == "<user_input>\nhola, ¿qué tal?\n</user_input>"
    assert [e["node"] for e in node_events(graph_logs)][-2:] == ["personal", "auditor"]

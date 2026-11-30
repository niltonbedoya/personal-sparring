"""S6 / D3: Case A (work, business, time and load) rendered into 4 deterministic blocks."""

from __future__ import annotations

from sqlmodel import Session

from personal_sparring.domain.models import FrontWeight
from tests.graph_support import approved, case_a, intent, prompt

HEADINGS = (
    "🧊 Destilado en frío",
    "⚖️ Chequeo de carga y sesgos",
    "❓ 3 preguntas filtro",
    "👣 Siguiente paso mínimo",
)


def seed(h, user_id: str) -> None:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.upsert_profile(professional_biases=["BIAS-MARK"], cognitive_style="COG-MARK")
        repo.upsert_front("FRONT-MARK", weight=FrontWeight.HIGH, status="en curso")


def laboral_turn(make, payload: str | None = None, *, with_fronts: bool = True):
    h = make(
        {"intent": [intent("laboral")], "laboral": [payload or case_a()], "auditor": [approved()]}
    )
    user_id = h.user()
    if with_fronts:
        seed(h, user_id)
    return h, h.turn(user_id, "¿Acepto otro cliente?")


def test_case_a_reply_has_the_four_blocks_in_order_with_exact_headings(make):
    _h, out = laboral_turn(make)
    positions = [out.reply.index(heading) for heading in HEADINGS]
    assert positions == sorted(positions)
    assert out.reply.startswith(HEADINGS[0])
    assert out.node == "laboral" and out.llm_generated is True


def test_case_a_blocks_carry_each_field_of_the_structured_answer(make):
    _h, out = laboral_turn(make)
    blocks = {
        heading: out.reply.split(heading, 1)[1].split("\n\n", 1)[0].strip()
        for heading in (HEADINGS[0], HEADINGS[3])
    }
    assert blocks[HEADINGS[0]] == "Quieres sumar un cliente sin soltar nada."
    assert blocks[HEADINGS[3]] == "Pide una semana para responder."
    check = out.reply.split(HEADINGS[1], 1)[1].split(HEADINGS[2], 1)[0]
    assert "Ya cargas con FRONT-MARK en peso alto." in check
    assert "Frentes implicados: FRONT-MARK" in check
    assert "Sesgos detectados: BIAS-MARK" in check


def test_case_a_numbers_the_three_filter_questions(make):
    _h, out = laboral_turn(make)
    questions = out.reply.split(HEADINGS[2], 1)[1].split(HEADINGS[3], 1)[0].strip()
    assert questions.splitlines() == [
        "1. ¿Qué dejas de hacer?",
        "2. ¿Qué validas antes?",
        "3. ¿Y si dices no?",
    ]


def test_case_a_omits_empty_front_and_bias_lines(make):
    payload = case_a(frentes_referenciados=[], sesgos_detectados=[])
    _h, out = laboral_turn(make, payload, with_fronts=False)  # no fronts: none to reference
    check = out.reply.split(HEADINGS[1], 1)[1].split(HEADINGS[2], 1)[0].strip()
    assert check == "Ya cargas con FRONT-MARK en peso alto."
    assert "Frentes implicados" not in out.reply
    assert "Sesgos detectados" not in out.reply


def test_case_a_uses_structured_output_with_purpose_laboral(make):
    h, _out = laboral_turn(make)
    assert h.llm.purposes()[:2] == ["intent", "laboral"]
    call = h.llm.calls[1]
    # complete_structured appends the JSON schema instruction after the fenced message.
    assert call.messages[-2].content == "<user_input>\n¿Acepto otro cliente?\n</user_input>"
    schema = call.messages[-1].content
    for field in ("destilado", "chequeo_carga", "frentes_referenciados", "preguntas_filtro"):
        assert field in schema


def test_laboral_prompt_demands_contrast_against_real_fronts_and_biases(make):
    h, _out = laboral_turn(make)
    system = h.llm.calls[1].messages[0].content
    for expected in ("active fronts", "recorded biases", "new fronts", "over-engineering"):
        assert expected in system
    assert "exactly 3" in system
    assert "2 lines" in system
    text = prompt(h.llm.calls[1])
    assert "FRONT-MARK" in text and "BIAS-MARK" in text
    assert "COG-MARK" not in text

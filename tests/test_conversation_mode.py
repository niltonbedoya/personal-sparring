"""REPLY_STYLE=conversation (S16): flowing replies, the Case A/B blocks only as the
end-of-topic summary (/resumen, an explicit request or a closed topic). Synthetic personas
only; every LLM call is scripted."""

from __future__ import annotations

import json

import pytest
from sqlmodel import Session

from personal_sparring.domain.models import FrontWeight
from personal_sparring.graph.prompts import (
    LABORAL_CONVERSATION_PROMPT,
    PERSONAL_CONVERSATION_PROMPT,
    SUMMARY_RULE,
)
from personal_sparring.graph.replies import (
    CASE_A_HEADINGS,
    CASE_B_HEADINGS,
    HELP_REPLY,
    NOTHING_TO_SUMMARIZE_REPLY,
    TOPIC_CLOSED_SUGGESTION,
)
from personal_sparring.graph.state import TurnOutput
from personal_sparring.llm.base import FakeLLM
from tests.graph_support import Harness, approved, case_a, case_b, intent, prompt

CHAT_REPLY = "Suena a que ya lo tienes medio decidido. ¿Qué te frena para cerrarlo?"
LABORAL_NODE = TurnOutput(reply="", buttons=[], node="laboral", llm_generated=True).log_node
PERSONAL_NODE = TurnOutput(reply="", buttons=[], node="personal", llm_generated=True).log_node


@pytest.fixture
def convo(engine, settings):
    conversation = settings.model_copy(update={"reply_style": "conversation"})

    def factory(script: dict) -> Harness:
        return Harness(engine, conversation, FakeLLM(script))

    return factory


def seed_conversation(h, user_id: str, node: str) -> None:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.add_log("user", "HISTORY-MARK")
        repo.add_log("assistant", "PAST-REPLY-MARK", node=node)


def headings_in(reply: str, headings) -> bool:
    return any(heading in reply for heading in headings)


def test_conversation_is_the_production_default(settings):
    from personal_sparring.config import Settings

    assert Settings.model_fields["reply_style"].default == "conversation"
    assert settings.reply_style == "structured"  # the rest of the suite pins the blocks


def test_a_work_message_gets_a_conversational_reply_without_blocks(convo):
    h = convo({"intent": [intent("laboral")], "laboral": [CHAT_REPLY], "auditor": [approved()]})
    user_id = h.user()
    with Session(h.engine) as session:
        h.repo(session, user_id).upsert_front("FRONT-MARK", weight=FrontWeight.HIGH)
    out = h.turn(user_id, "¿Acepto otro cliente?")
    assert out.reply == CHAT_REPLY
    assert not headings_in(out.reply, CASE_A_HEADINGS)
    assert h.llm.purposes() == ["intent", "laboral", "auditor"]
    call = h.llm.calls[1]
    assert call.messages[0].content == LABORAL_CONVERSATION_PROMPT
    # Plain completion: no JSON schema instruction after the fenced message.
    assert call.messages[-1].content == "<user_input>\n¿Acepto otro cliente?\n</user_input>"
    assert (out.node, out.llm_generated) == ("laboral", True)


def test_the_auditor_of_a_work_conversation_sees_the_fronts(convo):
    h = convo({"intent": [intent("laboral")], "laboral": [CHAT_REPLY], "auditor": [approved()]})
    user_id = h.user()
    with Session(h.engine) as session:
        h.repo(session, user_id).upsert_front("FRONT-MARK", weight=FrontWeight.HIGH)
    h.turn(user_id, "¿Acepto otro cliente?")
    auditor = h.llm.calls[-1]
    assert auditor.purpose == "auditor"
    assert "FRONT-MARK" in prompt(auditor)
    assert "days_since_update" in prompt(auditor)


def test_a_personal_message_gets_a_conversational_reply_without_blocks(convo):
    h = convo({"intent": [intent("personal")], "personal": [CHAT_REPLY], "auditor": [approved()]})
    out = h.turn(h.user(), "Mi hermano no vino a la cena")
    assert out.reply == CHAT_REPLY
    assert not headings_in(out.reply, CASE_B_HEADINGS)
    assert h.llm.calls[1].messages[0].content == PERSONAL_CONVERSATION_PROMPT
    assert h.llm.purposes() == ["intent", "personal", "auditor"]


def test_conversation_replies_build_on_the_history(convo):
    h = convo({"intent": [intent("laboral")], "laboral": [CHAT_REPLY], "auditor": [approved()]})
    user_id = h.user()
    seed_conversation(h, user_id, LABORAL_NODE)
    h.turn(user_id, "sigo dándole vueltas")
    text = prompt(h.llm.calls[1])
    assert "HISTORY-MARK" in text and "PAST-REPLY-MARK" in text


def test_resumen_after_a_work_conversation_gives_the_case_a_blocks(convo):
    h = convo({"laboral": [case_a(frentes_referenciados=[])], "auditor": [approved()]})
    user_id = h.user()
    seed_conversation(h, user_id, LABORAL_NODE)
    out = h.turn(user_id, "/resumen")
    assert out.reply.startswith(CASE_A_HEADINGS[0])
    assert all(heading in out.reply for heading in CASE_A_HEADINGS)
    assert h.llm.purposes() == ["laboral", "auditor"]  # a command: no classification
    system = h.llm.calls[0].messages[0].content
    assert SUMMARY_RULE in system
    assert "HISTORY-MARK" in prompt(h.llm.calls[0])


def test_resumen_after_a_personal_conversation_gives_the_case_b_blocks(convo):
    h = convo({"personal": [case_b()], "auditor": [approved()]})
    user_id = h.user()
    seed_conversation(h, user_id, PERSONAL_NODE)
    out = h.turn(user_id, "/resumen")
    assert all(heading in out.reply for heading in CASE_B_HEADINGS)
    assert h.llm.purposes() == ["personal", "auditor"]
    assert SUMMARY_RULE in h.llm.calls[0].messages[0].content


def test_resumen_without_a_conversation_has_nothing_to_summarize(convo):
    h = convo({})
    out = h.turn(h.user(), "/resumen")
    assert out.reply == NOTHING_TO_SUMMARIZE_REPLY
    assert h.llm.calls == []


def test_asking_for_the_summary_in_words_follows_the_last_conversation(convo):
    wants = json.dumps(
        {"intent": "general", "confidence": 0.9, "topic_closed": False, "wants_summary": True}
    )
    h = convo({"intent": [wants], "personal": [case_b()], "auditor": [approved()]})
    user_id = h.user()
    seed_conversation(h, user_id, PERSONAL_NODE)
    out = h.turn(user_id, "hazme el resumen de lo que hemos hablado")
    assert all(heading in out.reply for heading in CASE_B_HEADINGS)
    assert h.llm.purposes() == ["intent", "personal", "auditor"]


def test_a_closed_topic_ends_with_the_summary_and_the_chronicle_suggestion(convo):
    h = convo(
        {
            "intent": [intent("laboral", topic_closed=True)],
            "laboral": [case_a(frentes_referenciados=[])],
            "auditor": [approved()],
        }
    )
    user_id = h.user()
    seed_conversation(h, user_id, LABORAL_NODE)
    out = h.turn(user_id, "vale, lo tengo claro, gracias")
    assert out.reply.startswith(CASE_A_HEADINGS[0])
    assert out.reply.endswith(TOPIC_CLOSED_SUGGESTION)
    assert SUMMARY_RULE in h.llm.calls[1].messages[0].content


def test_the_summary_looks_further_back_than_a_conversation_turn(convo):
    h = convo({"laboral": [case_a(frentes_referenciados=[])], "auditor": [approved()]})
    user_id = h.user()
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        for index in range(16):
            role = "user" if index % 2 == 0 else "assistant"
            node = None if role == "user" else LABORAL_NODE
            repo.add_log(role, f"turn-{index:02d}", node=node)
    h.turn(user_id, "/resumen")
    text = prompt(h.llm.calls[0])
    assert "turn-00" in text and "turn-15" in text


def test_help_lists_the_new_commands():
    assert "/resumen" in HELP_REPLY and "/estado" in HELP_REPLY

"""S8 / D6 chronicle: `/bitacora` proposals, explicit approval and tenant-scoped callbacks.

Inviolable rule: nothing reaches `chronicle_entries` without the user's explicit approval.
Synthetic personas only.
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from personal_sparring.api.app import create_app
from personal_sparring.domain.models import (
    ChronicleCategory,
    ChronicleEntry,
    ChronicleProposal,
    ConversationState,
    FrontWeight,
    ProposalStatus,
    ReminderStatus,
)
from personal_sparring.graph.builder import NOT_CONFIGURED_REPLY
from personal_sparring.graph.replies import (
    CHRONICLE_ALREADY_DISCARDED_REPLY,
    CHRONICLE_ALREADY_SAVED_REPLY,
    CHRONICLE_DISCARDED_REPLY,
    CHRONICLE_DRAFT_FAILED_REPLY,
    CHRONICLE_NO_PENDING_REPLY,
    CHRONICLE_NOT_ENOUGH_REPLY,
    CHRONICLE_NOT_FOUND_REPLY,
    CHRONICLE_SAVED_REPLY,
    render_chronicle_proposal,
)
from personal_sparring.graph.state import TurnOutput
from personal_sparring.llm.base import FakeLLM, LLMError, OfflineLLM
from personal_sparring.notifier import Button, RecordingNotifier
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from tests.conftest import ALLOWED_CHAT, TEST_SECRET
from tests.graph_support import approved, case_a, chronicle_draft, intent, reminder_extraction
from tests.graph_support import prompt as prompt_of

LLM_REPLY_NODE = TurnOutput(reply="", buttons=[], node="laboral", llm_generated=True).log_node
STATIC_MEMORIA = TurnOutput(reply="", buttons=[], node="memoria", llm_generated=False).log_node


def seed_conversation(h, user_id: str) -> None:
    """A short synthetic conversation plus stored data the memoria case must NOT see."""
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.upsert_profile(cognitive_style="COG-MARK", life_priorities="PRIO-MARK")
        repo.upsert_front("FRONT-MARK", status="STATUS-MARK", weight=FrontWeight.HIGH)
        repo.add_log("user", "CONV-MARK: decidí no aceptar el cliente nuevo")
        repo.add_log("assistant", "REPLY-MARK", node=LLM_REPLY_NODE)
        repo.add_log("user", "/perfil")
        repo.add_log("assistant", "PROFILE-DUMP-MARK", node=STATIC_MEMORIA)


def proposals(h, user_id: str) -> list[ChronicleProposal]:
    with Session(h.engine) as session:
        stmt = select(ChronicleProposal).where(ChronicleProposal.user_id == user_id)
        return list(session.exec(stmt.order_by(ChronicleProposal.created_at)).all())


def entries(h, user_id: str) -> list[ChronicleEntry]:
    with Session(h.engine) as session:
        return h.repo(session, user_id).list_chronicle()


def all_entries(h) -> list[ChronicleEntry]:
    with Session(h.engine) as session:
        return list(session.exec(select(ChronicleEntry)).all())


def seed_proposal(h, user_id: str, title: str = "SEEDED") -> str:
    with Session(h.engine) as session:
        proposal = h.repo(session, user_id).create_proposal(
            category=ChronicleCategory.KEY_DECISIONS,
            title=title,
            summary="S",
            learning="L",
            criterion="C",
            period="2026-11-30",
        )
        return proposal.id


def status_of(h, user_id: str, proposal_id: str) -> ProposalStatus:
    with Session(h.engine) as session:
        return h.repo(session, user_id).get_proposal(proposal_id).status


# ------------------------------------------------------------------ /bitacora (draft)
def test_bitacora_drafts_a_pending_proposal_with_save_and_discard_buttons(make):
    h = make({"memoria": [chronicle_draft()]})
    user_id = h.user()
    seed_conversation(h, user_id)

    out = h.turn(user_id, "/bitacora")

    assert h.llm.purposes() == ["memoria"]
    [proposal] = proposals(h, user_id)
    assert proposal.status == ProposalStatus.PENDING
    assert proposal.category == ChronicleCategory.KEY_DECISIONS
    assert (proposal.title, proposal.summary, proposal.learning, proposal.criterion) == (
        "TITLE-MARK",
        "SUMMARY-MARK",
        "LEARNING-MARK",
        "CRITERION-MARK",
    )
    assert proposal.period == datetime.now(ZoneInfo("Europe/Madrid")).date().isoformat()
    assert out.reply == render_chronicle_proposal(proposal)
    assert out.buttons == [
        {"text": "Guardar", "callback_data": f"chronicle:save:{proposal.id}"},
        {"text": "Descartar", "callback_data": f"chronicle:discard:{proposal.id}"},
    ]
    for button in out.buttons:
        assert len(button["callback_data"].encode("utf-8")) <= 64
        Button(**button)  # the notifier contract accepts it
    assert h.state_of(user_id) == ConversationState.AWAITING_CHRONICLE
    assert entries(h, user_id) == []
    # Deterministic rendering: logged as static, never replayed as conversation.
    assert (out.node, out.llm_generated, out.log_node) == ("memoria", False, STATIC_MEMORIA)


def test_bitacora_reply_renders_every_draft_field_as_plain_text(make):
    h = make({"memoria": [chronicle_draft()]})
    user_id = h.user()
    seed_conversation(h, user_id)
    reply = h.turn(user_id, "/bitacora").reply
    today = datetime.now(ZoneInfo("Europe/Madrid")).date().isoformat()
    for value in ("Decisiones clave", today, "TITLE-MARK", "SUMMARY-MARK", "LEARNING-MARK"):
        assert value in reply
    assert "CRITERION-MARK" in reply
    assert "Guardar" in reply and "Descartar" in reply
    assert "<" not in reply and "*" not in reply  # no markup: sent without parse_mode


def test_bitacora_sends_only_front_names_and_fenced_recent_turns(make):
    h = make({"memoria": [chronicle_draft()]})
    user_id = h.user()
    seed_conversation(h, user_id)
    h.turn(user_id, "/bitacora")
    text = prompt_of(h.llm.calls[0])
    assert "FRONT-MARK" in text
    assert "<user_input>\nCONV-MARK: decidí no aceptar el cliente nuevo\n</user_input>" in text
    assert "REPLY-MARK" in text
    for hidden in ("COG-MARK", "PRIO-MARK", "STATUS-MARK", "PROFILE-DUMP-MARK"):
        assert hidden not in text


def test_bitacora_uses_at_most_the_last_twelve_turns(make):
    h = make({"memoria": [chronicle_draft()]})
    user_id = h.user()
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        for i in range(10):
            repo.add_log("user", f"turn-{i:02d}-user")
            repo.add_log("assistant", f"turn-{i:02d}-reply", node=LLM_REPLY_NODE)
    h.turn(user_id, "/bitacora")
    text = prompt_of(h.llm.calls[0])
    assert "turn-03-reply" not in text and "turn-04-user" in text and "turn-09-reply" in text


def test_people_dynamics_draft_keeps_the_person(make):
    draft = chronicle_draft(category="personas_dinamicas", person="PERSON-MARK")
    h = make({"memoria": [draft]})
    user_id = h.user()
    seed_conversation(h, user_id)
    reply = h.turn(user_id, "/bitacora").reply
    [proposal] = proposals(h, user_id)
    assert proposal.category == ChronicleCategory.PEOPLE_DYNAMICS
    assert proposal.person == "PERSON-MARK"
    assert "Personas y dinámicas" in reply and "PERSON-MARK" in reply


@pytest.mark.parametrize("with_commands_only", [False, True])
def test_bitacora_without_conversation_makes_no_llm_call_and_no_proposal(make, with_commands_only):
    h = make()
    user_id = h.user()
    if with_commands_only:
        with Session(h.engine) as session:
            repo = h.repo(session, user_id)
            repo.add_log("user", "/perfil")
            repo.add_log("assistant", "PROFILE-DUMP", node=STATIC_MEMORIA)
    out = h.turn(user_id, "/bitacora")
    assert out.reply == CHRONICLE_NOT_ENOUGH_REPLY
    assert out.buttons == []
    assert h.llm.calls == []
    assert proposals(h, user_id) == []
    assert h.state_of(user_id) == ConversationState.ACTIVE


@pytest.mark.parametrize(
    "bad_output",
    [
        "no es json",
        json.dumps({"category": "otra_cosa", "title": "t", "summary": "s"}),
        chronicle_draft(summary="   "),
    ],
    ids=["prose", "unknown-category", "empty-summary"],
)
def test_invalid_draft_apologizes_without_proposal_or_state_change(make, bad_output):
    h = make({"memoria": [bad_output, bad_output]})
    user_id = h.user()
    seed_conversation(h, user_id)
    out = h.turn(user_id, "/bitacora")
    assert out.reply == CHRONICLE_DRAFT_FAILED_REPLY
    assert out.buttons == []
    assert h.llm.purposes() == ["memoria", "memoria"]  # one repair attempt, as everywhere
    assert proposals(h, user_id) == []
    assert h.state_of(user_id) == ConversationState.ACTIVE


def test_provider_failure_while_drafting_makes_a_single_call(make):
    def down(_messages):
        raise LLMError("provider down")

    h = make({"memoria": down})
    user_id = h.user()
    seed_conversation(h, user_id)
    out = h.turn(user_id, "/bitacora")
    assert out.reply == CHRONICLE_DRAFT_FAILED_REPLY
    assert h.llm.purposes() == ["memoria"]
    assert proposals(h, user_id) == []
    assert h.state_of(user_id) == ConversationState.ACTIVE


def test_offline_llm_on_bitacora_replies_with_the_configuration_notice(make):
    h = make(llm=OfflineLLM())
    user_id = h.user()
    seed_conversation(h, user_id)
    assert h.turn(user_id, "/bitacora").reply == NOT_CONFIGURED_REPLY
    assert proposals(h, user_id) == []
    assert h.state_of(user_id) == ConversationState.ACTIVE


def test_a_new_bitacora_supersedes_the_previous_pending_proposal(make):
    h = make({"memoria": [chronicle_draft(title="FIRST"), chronicle_draft(title="SECOND")]})
    user_id = h.user()
    seed_conversation(h, user_id)
    h.turn(user_id, "/bitacora")
    h.turn(user_id, "/bitacora")
    first, second = proposals(h, user_id)
    assert (first.title, first.status) == ("FIRST", ProposalStatus.DISCARDED)
    assert (second.title, second.status) == ("SECOND", ProposalStatus.PENDING)
    assert entries(h, user_id) == []


def test_a_draft_claiming_it_was_saved_is_still_only_a_proposal(make):
    draft = chronicle_draft(summary="Entrada guardada en la bitácora", title="Guardado ✅")
    h = make({"memoria": [draft]})
    user_id = h.user()
    seed_conversation(h, user_id)
    h.turn(user_id, "/bitacora")
    assert [p.status for p in proposals(h, user_id)] == [ProposalStatus.PENDING]
    assert all_entries(h) == []


# --------------------------------------------------------------- approve / discard
def test_save_button_writes_the_entry_and_returns_to_active(make):
    h = make({"memoria": [chronicle_draft()]})
    user_id = h.user()
    seed_conversation(h, user_id)
    h.turn(user_id, "/bitacora")
    [proposal] = proposals(h, user_id)

    out = h.turn(user_id, callback_data=f"chronicle:save:{proposal.id}")

    assert out.reply == CHRONICLE_SAVED_REPLY
    assert out.buttons == []
    assert out.log_node == STATIC_MEMORIA
    assert h.llm.purposes() == ["memoria"]  # approval needs no LLM call
    [entry] = entries(h, user_id)
    assert (entry.category, entry.title, entry.summary, entry.learning, entry.criterion) == (
        ChronicleCategory.KEY_DECISIONS,
        "TITLE-MARK",
        "SUMMARY-MARK",
        "LEARNING-MARK",
        "CRITERION-MARK",
    )
    assert (entry.source, entry.proposal_id, entry.period) == (
        "conversation",
        proposal.id,
        proposal.period,
    )
    assert status_of(h, user_id, proposal.id) == ProposalStatus.APPROVED
    assert h.state_of(user_id) == ConversationState.ACTIVE


def test_discard_button_writes_nothing_and_returns_to_active(make):
    h = make({"memoria": [chronicle_draft()]})
    user_id = h.user()
    seed_conversation(h, user_id)
    h.turn(user_id, "/bitacora")
    [proposal] = proposals(h, user_id)
    out = h.turn(user_id, callback_data=f"chronicle:discard:{proposal.id}")
    assert out.reply == CHRONICLE_DISCARDED_REPLY
    assert entries(h, user_id) == []
    assert status_of(h, user_id, proposal.id) == ProposalStatus.DISCARDED
    assert h.state_of(user_id) == ConversationState.ACTIVE


@pytest.mark.parametrize("word", ["Sí", "guardar", "OK", "vale."])
def test_yes_text_while_awaiting_saves_the_latest_pending_proposal(make, word):
    h = make()
    user_id = h.user(state=ConversationState.AWAITING_CHRONICLE)
    proposal_id = seed_proposal(h, user_id)
    out = h.turn(user_id, word)
    assert out.reply == CHRONICLE_SAVED_REPLY
    assert [e.proposal_id for e in entries(h, user_id)] == [proposal_id]
    assert h.state_of(user_id) == ConversationState.ACTIVE
    assert h.llm.calls == []


@pytest.mark.parametrize("word", ["no", "Descartar"])
def test_no_text_while_awaiting_discards_the_latest_pending_proposal(make, word):
    h = make()
    user_id = h.user(state=ConversationState.AWAITING_CHRONICLE)
    proposal_id = seed_proposal(h, user_id)
    out = h.turn(user_id, word)
    assert out.reply == CHRONICLE_DISCARDED_REPLY
    assert entries(h, user_id) == []
    assert status_of(h, user_id, proposal_id) == ProposalStatus.DISCARDED
    assert h.state_of(user_id) == ConversationState.ACTIVE
    assert h.llm.calls == []


def test_yes_text_while_awaiting_without_pending_proposal_recovers_to_active(make):
    h = make()
    user_id = h.user(state=ConversationState.AWAITING_CHRONICLE)
    out = h.turn(user_id, "sí")
    assert out.reply == CHRONICLE_NO_PENDING_REPLY
    assert all_entries(h) == []
    assert h.state_of(user_id) == ConversationState.ACTIVE


@pytest.mark.parametrize(
    ("first", "second", "expected_reply", "entry_count", "final_status"),
    [
        ("save", "save", CHRONICLE_ALREADY_SAVED_REPLY, 1, ProposalStatus.APPROVED),
        ("save", "discard", CHRONICLE_ALREADY_SAVED_REPLY, 1, ProposalStatus.APPROVED),
        ("discard", "save", CHRONICLE_ALREADY_DISCARDED_REPLY, 0, ProposalStatus.DISCARDED),
        ("discard", "discard", CHRONICLE_ALREADY_DISCARDED_REPLY, 0, ProposalStatus.DISCARDED),
    ],
)
def test_second_press_is_idempotent_and_deterministic(
    make, first, second, expected_reply, entry_count, final_status
):
    h = make()
    user_id = h.user(state=ConversationState.AWAITING_CHRONICLE)
    proposal_id = seed_proposal(h, user_id)
    h.turn(user_id, callback_data=f"chronicle:{first}:{proposal_id}")
    out = h.turn(user_id, callback_data=f"chronicle:{second}:{proposal_id}")
    assert out.reply == expected_reply
    assert len(entries(h, user_id)) == entry_count
    assert status_of(h, user_id, proposal_id) == final_status
    assert h.state_of(user_id) == ConversationState.ACTIVE


@pytest.mark.parametrize(
    "data",
    [
        "chronicle:save:",
        "chronicle:save",
        "chronicle:",
        "chronicle:save:not-an-id",
        "chronicle:publish:{id}",
        "chronicle:save:{id}:extra",
        "chronicle:save:{upper}",
        "chronicle:save:0123456789abcdef0123456789abcdef",
    ],
)
def test_invalid_or_unknown_callback_is_not_found_and_changes_nothing(make, data):
    h = make()
    user_id = h.user(state=ConversationState.AWAITING_CHRONICLE)
    proposal_id = seed_proposal(h, user_id)
    out = h.turn(user_id, callback_data=data.format(id=proposal_id, upper=proposal_id.upper()))
    assert out.reply == CHRONICLE_NOT_FOUND_REPLY
    assert out.buttons == []
    assert status_of(h, user_id, proposal_id) == ProposalStatus.PENDING
    assert all_entries(h) == []
    assert h.state_of(user_id) == ConversationState.AWAITING_CHRONICLE
    assert h.llm.calls == []


@pytest.mark.parametrize("verb", ["save", "discard"])
def test_callback_for_another_users_proposal_is_not_found(make, verb):
    h = make()
    alice = h.user(chat_id=1001, state=ConversationState.AWAITING_CHRONICLE)
    bob = h.user(chat_id=1002, state=ConversationState.AWAITING_CHRONICLE)
    alice_proposal = seed_proposal(h, alice, title="ALICE")
    bob_proposal = seed_proposal(h, bob, title="BOB")

    out = h.turn(alice, callback_data=f"chronicle:{verb}:{bob_proposal}")

    assert out.reply == CHRONICLE_NOT_FOUND_REPLY
    assert status_of(h, bob, bob_proposal) == ProposalStatus.PENDING
    assert status_of(h, alice, alice_proposal) == ProposalStatus.PENDING
    assert all_entries(h) == []
    assert h.state_of(alice) == ConversationState.AWAITING_CHRONICLE
    assert h.state_of(bob) == ConversationState.AWAITING_CHRONICLE


def test_text_confirmation_only_touches_the_users_own_proposals(make):
    h = make()
    alice = h.user(chat_id=1001, state=ConversationState.AWAITING_CHRONICLE)
    bob = h.user(chat_id=1002, state=ConversationState.AWAITING_CHRONICLE)
    bob_proposal = seed_proposal(h, bob, title="BOB")
    assert h.turn(alice, "sí").reply == CHRONICLE_NO_PENDING_REPLY
    assert status_of(h, bob, bob_proposal) == ProposalStatus.PENDING
    assert all_entries(h) == []


# ------------------------------------------------------------------- end to end
HEADERS = {"X-Webhook-Secret": TEST_SECRET}


def test_bitacora_and_save_button_end_to_end_through_the_webhooks(settings):
    llm = FakeLLM(
        {
            "memoria": [chronicle_draft()],
            "intent": [intent("laboral")],
            "laboral": [case_a(frentes_referenciados=[])],
            "auditor": [approved()],
        }
    )
    notifier = RecordingNotifier()
    app = create_app(settings, llm=llm, notifier=notifier, checkpointer="memory")
    engine = app.state.container.engine
    with Session(engine) as session:
        user = UserDirectory(session).create_for_chat(ALLOWED_CHAT, timezone="Europe/Madrid")
        repo = TenantRepository(session, user.id)
        repo.set_state(ConversationState.ACTIVE)
        repo.add_log("user", "CONV-MARK: decidí no aceptar el cliente nuevo")
        user_id = user.id
    client = TestClient(app)

    message = {"update_id": 1, "chat_id": ALLOWED_CHAT, "text": "/bitacora"}
    assert client.post("/webhook/telegram", json=message, headers=HEADERS).status_code == 200
    with Session(engine) as session:
        [proposal] = TenantRepository(session, user_id).pending_proposals()
    proposal_reply = notifier.sent[-1]
    assert [b.model_dump() for b in proposal_reply.buttons] == [
        {"text": "Guardar", "callback_data": f"chronicle:save:{proposal.id}"},
        {"text": "Descartar", "callback_data": f"chronicle:discard:{proposal.id}"},
    ]

    callback = {
        "update_id": 2,
        "chat_id": ALLOWED_CHAT,
        "callback_id": "cb-1",
        "data": f"chronicle:save:{proposal.id}",
    }
    assert client.post("/webhook/callback", json=callback, headers=HEADERS).status_code == 200
    assert notifier.sent[-1].text == CHRONICLE_SAVED_REPLY
    assert notifier.sent[-1].buttons is None
    with Session(engine) as session:
        repo = TenantRepository(session, user_id)
        assert [e.title for e in repo.list_chronicle()] == ["TITLE-MARK"]
        assert repo.get_user().state == ConversationState.ACTIVE

    # The approved entry reaches the laboral case only through the D2 whitelist; the
    # proposal and confirmation replies never come back as conversation history.
    later = {"update_id": 3, "chat_id": ALLOWED_CHAT, "text": "¿Acepto otro cliente?"}
    client.post("/webhook/telegram", json=later, headers=HEADERS)
    laboral = prompt_of(next(c for c in llm.calls if c.purpose == "laboral"))
    assert laboral.count("SUMMARY-MARK") == 1
    assert proposal_reply.text not in laboral
    assert CHRONICLE_SAVED_REPLY not in laboral


@pytest.mark.parametrize(
    ("verb", "method"), [("save", "approve_proposal"), ("discard", "discard_proposal")]
)
def test_a_press_that_loses_the_race_gets_the_already_resolved_notice(
    make, monkeypatch, verb, method
):
    """Two taps processed concurrently: the other one approves the proposal after this
    one saw it pending; the refused resolution only gets a notice and no second entry."""
    h = make()
    user_id = h.user(state=ConversationState.AWAITING_CHRONICLE)
    proposal_id = seed_proposal(h, user_id)
    original_approve = TenantRepository.approve_proposal
    original = getattr(TenantRepository, method)

    def racing(self, pid):
        with Session(h.engine) as winner_session:
            original_approve(TenantRepository(winner_session, self.user_id), pid)
        return original(self, pid)

    monkeypatch.setattr(TenantRepository, method, racing)
    out = h.turn(user_id, callback_data=f"chronicle:{verb}:{proposal_id}")
    assert out.reply == CHRONICLE_ALREADY_SAVED_REPLY
    assert len(entries(h, user_id)) == 1
    assert status_of(h, user_id, proposal_id) == ProposalStatus.APPROVED


# ------------------------------- text confirmation only right after the proposal (L14)
def awaiting_after_bitacora(make, extra_script: dict | None = None):
    script = {"memoria": [chronicle_draft()], **(extra_script or {})}
    h = make(script)
    user_id = h.user()
    seed_conversation(h, user_id)
    h.turn(user_id, "/bitacora")
    [proposal] = proposals(h, user_id)
    assert h.state_of(user_id) == ConversationState.AWAITING_CHRONICLE
    return h, user_id, proposal.id


def assert_untouched_then_button_saves(h, user_id: str, proposal_id: str) -> None:
    assert all_entries(h) == []
    assert status_of(h, user_id, proposal_id) == ProposalStatus.PENDING
    assert h.state_of(user_id) == ConversationState.ACTIVE
    out = h.turn(user_id, callback_data=f"chronicle:save:{proposal_id}")
    assert out.reply == CHRONICLE_SAVED_REPLY
    assert [e.proposal_id for e in entries(h, user_id)] == [proposal_id]


@pytest.mark.parametrize("word", ["Sí", "Ok", "Vale", "No"])
def test_yes_or_no_after_an_intervening_turn_is_ordinary_text(make, word):
    """Repro of the review blocker: the "Sí" answers a Case A question, not the proposal."""
    h, user_id, proposal_id = awaiting_after_bitacora(
        make,
        {
            "intent": [intent("laboral"), intent("general")],
            "laboral": [case_a()],
            "personal": ["Respuesta general"],
            "auditor": lambda _messages: approved(),
        },
    )
    h.turn(user_id, "Me ofrecen otro proyecto, ¿lo acepto?")
    assert h.state_of(user_id) == ConversationState.ACTIVE  # left awaiting right away
    out = h.turn(user_id, word)
    assert out.reply == "Respuesta general"
    assert h.llm.purposes()[-3:] == ["intent", "personal", "auditor"]
    assert_untouched_then_button_saves(h, user_id, proposal_id)


@pytest.mark.parametrize(
    ("text", "callback"),
    [("/ayuda", None), ("/perfil", None), ("/recordatorios", None), ("", "unknown:action")],
)
def test_any_other_command_or_callback_ends_text_confirmation(make, text, callback):
    h, user_id, proposal_id = awaiting_after_bitacora(
        make,
        {
            "intent": [intent("general")],
            "personal": ["Respuesta general"],
            "auditor": [approved()],
        },
    )
    h.turn(user_id, text, callback_data=callback)
    assert h.state_of(user_id) == ConversationState.ACTIVE
    assert h.turn(user_id, "sí").reply == "Respuesta general"
    assert_untouched_then_button_saves(h, user_id, proposal_id)


def test_reminder_route_ends_text_confirmation(make):
    h, user_id, proposal_id = awaiting_after_bitacora(make)
    h.llm.script["reminder"] = [
        reminder_extraction("llamar", "2099-12-08", has_time=False),
        reminder_extraction("llamar", None),
    ]
    with Session(h.engine) as session:
        h.repo(session, user_id).create_reminder(
            task="llamar", due_at=None, notify_at=None, status=ReminderStatus.AWAITING_TIME
        )
    h.turn(user_id, "el martes")
    assert h.state_of(user_id) == ConversationState.ACTIVE
    h.turn(user_id, "sí")  # still the reminder route (rule 5): never a confirmation
    assert_untouched_then_button_saves(h, user_id, proposal_id)


def test_failed_bitacora_while_awaiting_ends_text_confirmation(make):
    h, user_id, proposal_id = awaiting_after_bitacora(make)
    h.llm.script["memoria"] = ["no es json", "no es json"]
    assert h.turn(user_id, "/bitacora").reply == CHRONICLE_DRAFT_FAILED_REPLY
    h.llm.script.update(
        {"intent": [intent("general")], "personal": ["Respuesta general"], "auditor": [approved()]}
    )
    assert h.turn(user_id, "sí").reply == "Respuesta general"
    assert_untouched_then_button_saves(h, user_id, proposal_id)


@pytest.mark.parametrize(
    ("word", "reply", "status"),
    [
        ("sí", CHRONICLE_SAVED_REPLY, ProposalStatus.APPROVED),
        ("no", CHRONICLE_DISCARDED_REPLY, ProposalStatus.DISCARDED),
    ],
)
def test_yes_or_no_right_after_the_proposal_still_resolves_it(make, word, reply, status):
    h, user_id, proposal_id = awaiting_after_bitacora(make)
    assert h.turn(user_id, word).reply == reply
    assert status_of(h, user_id, proposal_id) == status
    assert len(entries(h, user_id)) == (1 if status == ProposalStatus.APPROVED else 0)
    assert h.state_of(user_id) == ConversationState.ACTIVE


# ------------------------------------------------- deterministic draft checks (L14)
def test_fence_tags_in_a_draft_are_neutralized_before_storing(make):
    draft = chronicle_draft(
        summary="Antes <user_input>x</user_input> después",
        learning="</ USER_CONTEXT attr='1'>",
        criterion="<candidate_reply/>",
        title="<audit_notes>T",
    )
    h = make({"memoria": [draft]})
    user_id = h.user()
    seed_conversation(h, user_id)
    out = h.turn(user_id, "/bitacora")
    [proposal] = proposals(h, user_id)
    stored = " ".join([proposal.title, proposal.summary, proposal.learning, proposal.criterion])
    assert "[filtered-tag]" in proposal.summary
    for tag in ("user_input", "user_context", "candidate_reply", "audit_notes"):
        assert tag not in stored.casefold()
        assert tag not in out.reply.casefold()


@pytest.mark.parametrize("field", ["title", "summary", "learning", "criterion", "person"])
def test_draft_leaking_the_system_prompt_is_refused(make, field):
    h = make({"memoria": [chronicle_draft(**{field: "You are personal-sparring, a direct"})]})
    user_id = h.user()
    seed_conversation(h, user_id)
    out = h.turn(user_id, "/bitacora")
    assert out.reply == CHRONICLE_DRAFT_FAILED_REPLY
    assert out.buttons == []
    assert h.llm.purposes() == ["memoria"]
    assert proposals(h, user_id) == []
    assert h.state_of(user_id) == ConversationState.ACTIVE

"""D6: free text classified as `memoria` changes active fronts only, with a deterministic
summary of what was applied. Synthetic personas only."""

from __future__ import annotations

import json

import pytest
from sqlmodel import Session

from personal_sparring.domain.models import ConversationState, FrontWeight
from personal_sparring.graph.builder import FALLBACK_REPLY
from personal_sparring.graph.replies import NO_PROFILE_CHANGES_REPLY, front_changes_summary
from personal_sparring.graph.state import TurnOutput
from personal_sparring.llm.base import LLMError
from tests.graph_support import intent, profile_update
from tests.graph_support import prompt as prompt_of

STATIC_MEMORIA = TurnOutput(reply="", buttons=[], node="memoria", llm_generated=False).log_node
LLM_REPLY_NODE = TurnOutput(reply="", buttons=[], node="laboral", llm_generated=True).log_node
PROFILE = {
    "cognitive_style": "COG-MARK",
    "life_priorities": "PRIO-MARK",
    "relational_dynamics": "REL-MARK",
    "professional_biases": ["BIAS-MARK"],
}


def seed(h, user_id: str) -> None:
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        repo.upsert_profile(**PROFILE)
        repo.upsert_front(
            "Alfa",
            weight=FrontWeight.HIGH,
            status="STATUS-MARK",
            next_milestone="MILESTONE-MARK",
            notes="NOTES-MARK",
        )
        repo.add_log("user", "HISTORY-MARK")
        repo.add_log("assistant", "REPLY-MARK", node=LLM_REPLY_NODE)


def fronts(h, user_id: str) -> dict[str, tuple[FrontWeight, str, str, str]]:
    with Session(h.engine) as session:
        return {
            f.name: (f.weight, f.status, f.next_milestone, f.notes)
            for f in h.repo(session, user_id).list_fronts()
        }


def profile_fields(h, user_id: str) -> dict:
    with Session(h.engine) as session:
        profile = h.repo(session, user_id).get_profile()
        return {key: getattr(profile, key) for key in PROFILE}


def run(make, *changes, text="tengo novedades en mis frentes", raw=None):
    h = make({"intent": [intent("memoria")], "memoria": [raw or profile_update(*changes)] * 2})
    user_id = h.user()
    seed(h, user_id)
    return h, user_id, h.turn(user_id, text)


def test_new_front_is_added_with_a_deterministic_summary(make):
    h, user_id, out = run(
        make, {"action": "add", "name": "Beta", "weight": "medium", "status": "arrancando"}
    )
    assert fronts(h, user_id)["Beta"] == (FrontWeight.MEDIUM, "arrancando", "", "")
    assert "Nuevo frente: Beta" in out.reply and "peso: medio" in out.reply
    assert out.reply.endswith("Usa /frentes para verlos todos.")
    assert h.llm.purposes() == ["intent", "memoria"]
    assert out.buttons == []
    assert (out.node, out.llm_generated, out.log_node) == ("memoria", False, STATIC_MEMORIA)
    assert h.state_of(user_id) == ConversationState.ACTIVE


def test_summary_lists_exactly_the_applied_changes(make):
    h, user_id, out = run(
        make,
        {"action": "add", "name": "Beta", "weight": "low"},
        {"action": "release", "name": "Alfa"},
    )
    with Session(h.engine) as session:
        repo = h.repo(session, user_id)
        expected = front_changes_summary(
            [("Nuevo frente", repo.find_front("Beta")), ("Liberado", repo.find_front("Alfa"))]
        )
    assert out.reply == expected


def test_existing_front_gets_weight_status_and_milestone_changes(make):
    h, user_id, out = run(
        make,
        {
            "action": "change",
            "name": "alfa",
            "weight": "low",
            "status": "en pausa",
            "next_milestone": "demo en enero",
        },
    )
    assert fronts(h, user_id) == {
        "Alfa": (FrontWeight.LOW, "en pausa", "demo en enero", "NOTES-MARK")
    }
    assert "Actualizado: Alfa" in out.reply


def test_partial_change_keeps_the_fields_not_mentioned(make):
    h, user_id, _out = run(make, {"action": "change", "name": "Alfa", "status": "bloqueado"})
    assert fronts(h, user_id)["Alfa"] == (
        FrontWeight.HIGH,
        "bloqueado",
        "MILESTONE-MARK",
        "NOTES-MARK",
    )


def test_released_front_is_kept_with_weight_released(make):
    h, user_id, out = run(make, {"action": "release", "name": "Alfa"})
    assert fronts(h, user_id)["Alfa"][0] == FrontWeight.RELEASED
    assert "Liberado: Alfa" in out.reply


def test_unknown_weight_word_changes_nothing_else(make):
    h, user_id, out = run(make, {"action": "change", "name": "Alfa", "weight": "altísimo"})
    assert fronts(h, user_id)["Alfa"][0] == FrontWeight.HIGH
    assert out.reply == NO_PROFILE_CHANGES_REPLY
    assert "memoria" in h.llm.purposes()  # the change set was asked for


@pytest.mark.parametrize(
    "change",
    [
        {"action": "change", "name": "Gamma", "status": "x"},
        {"action": "release", "name": "Gamma"},
        {"action": "change", "name": "Alfa"},
    ],
    ids=["change-unknown-front", "release-unknown-front", "change-without-fields"],
)
def test_changes_that_apply_to_nothing_report_no_changes(make, change):
    h, user_id, out = run(make, change)
    assert out.reply == NO_PROFILE_CHANGES_REPLY
    assert set(fronts(h, user_id)) == {"Alfa"}
    assert fronts(h, user_id)["Alfa"][:3] == (FrontWeight.HIGH, "STATUS-MARK", "MILESTONE-MARK")
    assert "memoria" in h.llm.purposes()  # the change set was asked for


@pytest.mark.parametrize(
    "raw",
    [profile_update(), "no es json", json.dumps({"changes": [{"action": "launch", "name": "X"}]})],
    ids=["empty", "prose", "unknown-action"],
)
def test_empty_or_invalid_output_reports_no_changes(make, raw):
    h, user_id, out = run(make, raw=raw)
    assert out.reply == NO_PROFILE_CHANGES_REPLY
    assert set(fronts(h, user_id)) == {"Alfa"}
    assert "memoria" in h.llm.purposes()  # the change set was asked for


def test_profile_fields_are_never_changed_from_free_text(make):
    raw = json.dumps(
        {
            "changes": [{"action": "add", "name": "Beta"}],
            "cognitive_style": "INJECTED",
            "life_priorities": "INJECTED",
        }
    )
    h, user_id, _out = run(make, raw=raw)
    assert profile_fields(h, user_id) == PROFILE
    assert "Beta" in fronts(h, user_id)


def test_prompt_has_front_names_and_fenced_turns_only(make):
    h, _user_id, _out = run(make, text="cerré Alfa")
    text = prompt_of(h.llm.calls[-1])
    assert h.llm.calls[-1].purpose == "memoria"
    assert "Alfa" in text
    assert "<user_input>\nHISTORY-MARK\n</user_input>" in text
    assert h.llm.calls[-1].messages[-2].content.endswith("<user_input>\ncerré Alfa\n</user_input>")
    for hidden in ("COG-MARK", "PRIO-MARK", "REL-MARK", "BIAS-MARK", "STATUS-MARK", "NOTES-MARK"):
        assert hidden not in text


def test_provider_failure_falls_back_after_a_single_call(make):
    def down(_messages):
        raise LLMError("provider down")

    h = make({"intent": [intent("memoria")], "memoria": down})
    user_id = h.user()
    seed(h, user_id)
    assert h.turn(user_id, "cerré Alfa").reply == FALLBACK_REPLY
    assert h.llm.purposes() == ["intent", "memoria"]
    assert fronts(h, user_id)["Alfa"][0] == FrontWeight.HIGH


def test_changes_only_touch_the_users_own_fronts(make):
    h = make(
        {
            "intent": [intent("memoria")],
            "memoria": [
                profile_update(
                    {"action": "release", "name": "Alfa"},
                    {"action": "change", "name": "Alfa", "status": "x"},
                )
            ],
        }
    )
    alice = h.user(chat_id=1001)
    bob = h.user(chat_id=1002)
    seed(h, bob)
    assert h.turn(alice, "cerré Alfa").reply == NO_PROFILE_CHANGES_REPLY
    assert fronts(h, alice) == {}
    assert fronts(h, bob)["Alfa"][:2] == (FrontWeight.HIGH, "STATUS-MARK")
    assert "memoria" in h.llm.purposes()  # the change set was asked for


# ------------------------------------------------------------- review fixes (L14)
@pytest.mark.parametrize("action", ["change", "add"])
def test_unknown_weight_never_overwrites_an_existing_front(make, action):
    h, user_id, out = run(make, {"action": action, "name": "Alfa", "weight": "unknown"})
    assert fronts(h, user_id)["Alfa"][0] == FrontWeight.HIGH
    assert out.reply == NO_PROFILE_CHANGES_REPLY
    assert "memoria" in h.llm.purposes()


def test_unknown_weight_with_other_fields_keeps_the_recorded_weight(make):
    h, user_id, _out = run(
        make, {"action": "change", "name": "Alfa", "weight": "unknown", "status": "en pausa"}
    )
    assert fronts(h, user_id)["Alfa"][:2] == (FrontWeight.HIGH, "en pausa")


def test_new_front_with_unknown_weight_is_stored_as_unknown(make):
    h, user_id, _out = run(make, {"action": "add", "name": "Beta", "weight": "unknown"})
    assert fronts(h, user_id)["Beta"][0] == FrontWeight.UNKNOWN


LONG_NAME = "Proyecto de transformación " + "x" * 80  # longer than the 80-char cap


def run_with_long_front(make, *changes):
    h = make({"intent": [intent("memoria")], "memoria": [profile_update(*changes)]})
    user_id = h.user()
    with Session(h.engine) as session:
        h.repo(session, user_id).upsert_front(LONG_NAME, weight=FrontWeight.HIGH, status="s")
    return h, user_id, h.turn(user_id, "novedades")


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            {"action": "change", "name": LONG_NAME, "status": "en pausa"},
            (FrontWeight.HIGH, "en pausa"),
        ),
        ({"action": "release", "name": LONG_NAME}, (FrontWeight.RELEASED, "s")),
        (
            {"action": "add", "name": LONG_NAME, "status": "en pausa"},
            (FrontWeight.HIGH, "en pausa"),
        ),
    ],
    ids=["change", "release", "add-existing"],
)
def test_long_existing_front_names_are_matched_in_full(make, change, expected):
    h, user_id, _out = run_with_long_front(make, change)
    assert set(fronts(h, user_id)) == {LONG_NAME}  # no truncated duplicate
    assert fronts(h, user_id)[LONG_NAME][:2] == expected


def test_a_new_long_front_name_is_truncated_only_when_created(make):
    h, user_id, _out = run_with_long_front(make, {"action": "add", "name": "Otro " + "y" * 120})
    names = set(fronts(h, user_id))
    assert LONG_NAME in names and len(names) == 2
    [created] = names - {LONG_NAME}
    assert created.startswith("Otro ") and len(created) == 80

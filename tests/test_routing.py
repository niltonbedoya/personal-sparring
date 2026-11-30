"""D1: deterministic routing rules 1-5 (pure function, no LLM, no DB)."""

from __future__ import annotations

import pytest

from personal_sparring.domain.models import ConversationState
from personal_sparring.graph.routing import Action, RouteDecision, Target, route_turn

ACTIVE = ConversationState.ACTIVE
ONBOARDING = ConversationState.ONBOARDING
AWAITING = ConversationState.AWAITING_CHRONICLE


def route(
    text: str = "",
    *,
    callback_data: str | None = None,
    state: ConversationState = ACTIVE,
    awaiting_time: bool = False,
) -> RouteDecision:
    return route_turn(
        text=text,
        callback_data=callback_data,
        state=state,
        has_awaiting_time_reminder=awaiting_time,
    )


# ------------------------------------------------------------------ rule 1: callbacks
def test_chronicle_callback_routes_to_memoria():
    decision = route(callback_data="chronicle:save:abc")
    assert decision == RouteDecision(Target.MEMORIA, Action.CHRONICLE_CALLBACK)


def test_unknown_callback_is_answered_directly():
    decision = route(callback_data="other:thing")
    assert decision == RouteDecision(Target.REPLY, Action.UNKNOWN_CALLBACK)


def test_callback_wins_over_state_and_pending_reminder():
    decision = route(callback_data="chronicle:discard:x", state=ONBOARDING, awaiting_time=True)
    assert decision.target is Target.MEMORIA


# ------------------------------------------------------------------ rule 2: commands
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("/bitacora", RouteDecision(Target.MEMORIA, Action.CHRONICLE_COMMAND)),
        ("/recordatorios", RouteDecision(Target.REMINDER, Action.REMINDERS_COMMAND)),
        ("/cancelar", RouteDecision(Target.REMINDER, Action.CANCEL_REMINDER)),
        ("/perfil", RouteDecision(Target.MEMORIA, Action.PROFILE)),
        ("/frentes", RouteDecision(Target.MEMORIA, Action.FRONTS)),
        ("/ayuda", RouteDecision(Target.REPLY, Action.HELP)),
        ("/help", RouteDecision(Target.REPLY, Action.HELP)),
        ("/start", RouteDecision(Target.PERSONAL, Action.START)),
    ],
)
def test_commands_route_deterministically(command, expected):
    assert route(command) == expected


@pytest.mark.parametrize("command", ["/AYUDA", "/Ayuda@MiSparringBot", "  /ayuda  extra args"])
def test_commands_are_case_insensitive_and_accept_bot_suffix(command):
    assert route(command) == RouteDecision(Target.REPLY, Action.HELP)


def test_commands_win_over_onboarding_state():
    assert route("/perfil", state=ONBOARDING) == RouteDecision(Target.MEMORIA, Action.PROFILE)


def test_skip_during_onboarding_finishes_onboarding():
    decision = route("/saltar", state=ONBOARDING)
    assert decision == RouteDecision(Target.PERSONAL, Action.SKIP_ONBOARDING)


def test_skip_outside_onboarding_is_not_a_deterministic_command():
    assert route("/saltar", state=ACTIVE).target is Target.CLASSIFY


def test_unknown_command_falls_through_to_classification():
    assert route("/desconocido").target is Target.CLASSIFY


def test_slash_inside_text_is_not_a_command():
    assert route("hola /ayuda").target is Target.CLASSIFY


# ------------------------------------------------------------------ rule 3: onboarding
def test_free_text_during_onboarding_goes_to_personal_onboarding():
    decision = route("soy ingeniera", state=ONBOARDING)
    assert decision == RouteDecision(Target.PERSONAL, Action.ONBOARDING)


def test_onboarding_wins_over_pending_reminder():
    assert route("mañana", state=ONBOARDING, awaiting_time=True).action is Action.ONBOARDING


# ------------------------------------------------------------- rule 4: chronicle yes/no
@pytest.mark.parametrize("word", ["guardar", "si", "sí", "SÍ", "Ok", "vale", " Vale! ", "Sí."])
def test_yes_words_while_awaiting_chronicle_approve(word):
    decision = route(word, state=AWAITING)
    assert decision == RouteDecision(Target.MEMORIA, Action.CHRONICLE_APPROVE)


@pytest.mark.parametrize("word", ["descartar", "no", "NO", "Descartar."])
def test_no_words_while_awaiting_chronicle_discard(word):
    decision = route(word, state=AWAITING)
    assert decision == RouteDecision(Target.MEMORIA, Action.CHRONICLE_DISCARD)


def test_other_text_while_awaiting_chronicle_is_not_a_confirmation():
    assert route("sí, pero primero cuéntame otra cosa", state=AWAITING).target is Target.CLASSIFY


def test_yes_words_outside_awaiting_state_are_free_text():
    assert route("sí", state=ACTIVE).target is Target.CLASSIFY


def test_chronicle_confirmation_wins_over_pending_reminder():
    assert route("vale", state=AWAITING, awaiting_time=True).target is Target.MEMORIA


# -------------------------------------------------------- rule 5: reminder awaiting time
def test_pending_awaiting_time_reminder_routes_to_reminder():
    decision = route("el martes a las 10", awaiting_time=True)
    assert decision == RouteDecision(Target.REMINDER, Action.AWAITING_TIME)


# ----------------------------------------------------------------- rule 6: hand-off
def test_plain_free_text_needs_llm_classification():
    decision = route("¿Acepto el nuevo proyecto?")
    assert decision == RouteDecision(Target.CLASSIFY, Action.CLASSIFY)


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("/bitácora", RouteDecision(Target.MEMORIA, Action.CHRONICLE_COMMAND)),
        ("/BITÁCORA@MiSparringBot", RouteDecision(Target.MEMORIA, Action.CHRONICLE_COMMAND)),
        ("/recordatórios", RouteDecision(Target.REMINDER, Action.REMINDERS_COMMAND)),
        ("/ayúda", RouteDecision(Target.REPLY, Action.HELP)),
    ],
)
def test_accented_commands_match_their_plain_form(command, expected):
    assert route(command) == expected


def test_accented_skip_during_onboarding():
    decision = route("/sáltar", state=ONBOARDING)
    assert decision == RouteDecision(Target.PERSONAL, Action.SKIP_ONBOARDING)

"""Multi-tenant isolation (OWASP A01) and chronicle approval invariant."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from personal_sparring.domain.models import (
    ChronicleCategory,
    ConversationState,
    FrontWeight,
    ProposalStatus,
    ReminderStatus,
)
from personal_sparring.persistence.repositories import (
    NotFoundError,
    TenantRepository,
    UserDirectory,
)


@pytest.fixture
def two_users(session):
    directory = UserDirectory(session)
    alice = directory.create_for_chat(1001, display_name="Alice")
    bob = directory.create_for_chat(1002, display_name="Bob")
    return TenantRepository(session, alice.id), TenantRepository(session, bob.id)


def test_new_user_starts_in_onboarding(session):
    user = UserDirectory(session).create_for_chat(5, display_name="Zoe")
    assert user.state == ConversationState.ONBOARDING
    assert user.id and len(user.id) >= 32


def test_directory_finds_user_by_chat_id(session):
    directory = UserDirectory(session)
    created = directory.create_for_chat(77, display_name="Kim")
    assert directory.get_by_chat_id(77).id == created.id
    assert directory.get_by_chat_id(78) is None


def test_duplicate_chat_id_is_rejected(session):
    directory = UserDirectory(session)
    directory.create_for_chat(9, display_name="A")
    with pytest.raises(ValueError):
        directory.create_for_chat(9, display_name="B")


def test_fronts_are_isolated_per_user(two_users):
    alice, bob = two_users
    front = alice.upsert_front("Launch shop", status="active", weight=FrontWeight.HIGH)
    bob.upsert_front("Write novel", status="paused", weight=FrontWeight.LOW)

    assert [f.name for f in alice.list_fronts()] == ["Launch shop"]
    assert [f.name for f in bob.list_fronts()] == ["Write novel"]
    assert bob.get_front(front.id) is None


def test_upsert_front_updates_existing_by_name(two_users):
    alice, _ = two_users
    alice.upsert_front("Launch shop", status="active", weight=FrontWeight.HIGH)
    alice.upsert_front("launch shop", status="done", weight=FrontWeight.RELEASED)
    fronts = alice.list_fronts()
    assert len(fronts) == 1
    assert fronts[0].status == "done"
    assert fronts[0].weight == FrontWeight.RELEASED


def test_profile_is_isolated_per_user(two_users):
    alice, bob = two_users
    alice.upsert_profile(role_context="Baker", cognitive_style="solution-first")
    assert alice.get_profile().role_context == "Baker"
    assert bob.get_profile() is None


def test_logs_are_isolated_and_ordered(two_users):
    alice, bob = two_users
    alice.add_log("user", "hello")
    alice.add_log("assistant", "hi", node="personal")
    bob.add_log("user", "bob secret")
    assert [log.content for log in alice.recent_logs(10)] == ["hello", "hi"]
    assert all(log.content != "bob secret" for log in alice.recent_logs(10))


def test_chronicle_entry_requires_approved_proposal(two_users):
    alice, _ = two_users
    proposal = alice.create_proposal(
        category=ChronicleCategory.KEY_DECISIONS,
        title="Focus",
        summary="Close module A before B",
        learning="Scope creep costs weeks",
        criterion="One module at a time",
    )
    assert proposal.status == ProposalStatus.PENDING
    assert alice.list_chronicle() == []

    entry = alice.approve_proposal(proposal.id)
    assert entry.title == "Focus"
    assert [e.title for e in alice.list_chronicle()] == ["Focus"]
    assert alice.get_proposal(proposal.id).status == ProposalStatus.APPROVED


def test_discarded_proposal_never_reaches_chronicle(two_users):
    alice, _ = two_users
    proposal = alice.create_proposal(
        category=ChronicleCategory.PEOPLE_DYNAMICS,
        title="Talk",
        summary="s",
        learning="l",
        criterion="c",
        person="Partner",
    )
    alice.discard_proposal(proposal.id)
    assert alice.list_chronicle() == []
    with pytest.raises(ValueError):
        alice.approve_proposal(proposal.id)


def test_proposal_cannot_be_approved_twice(two_users):
    alice, _ = two_users
    proposal = alice.create_proposal(
        category=ChronicleCategory.KEY_DECISIONS,
        title="t",
        summary="s",
        learning="l",
        criterion="c",
    )
    alice.approve_proposal(proposal.id)
    with pytest.raises(ValueError):
        alice.approve_proposal(proposal.id)
    assert len(alice.list_chronicle()) == 1


def test_user_cannot_approve_another_users_proposal(two_users):
    alice, bob = two_users
    proposal = bob.create_proposal(
        category=ChronicleCategory.KEY_DECISIONS,
        title="t",
        summary="s",
        learning="l",
        criterion="c",
    )
    with pytest.raises(NotFoundError):
        alice.approve_proposal(proposal.id)
    assert bob.list_chronicle() == []


def test_reminders_are_isolated(two_users):
    alice, bob = two_users
    due = datetime.now(UTC) + timedelta(days=1)
    reminder = alice.create_reminder(
        task="Call bank", due_at=due, notify_at=due - timedelta(hours=1)
    )
    assert reminder.status == ReminderStatus.PENDING
    assert bob.get_reminder(reminder.id) is None
    assert [r.task for r in alice.list_reminders()] == ["Call bank"]
    assert bob.list_reminders() == []


def test_state_transitions_are_persisted(two_users):
    alice, _ = two_users
    alice.set_state(ConversationState.ACTIVE)
    assert alice.get_user().state == ConversationState.ACTIVE


def test_naive_datetimes_are_rejected(two_users):
    alice, _ = two_users
    with pytest.raises(ValueError):
        alice.create_reminder(task="x", due_at=datetime(2030, 1, 1, 10, 0), notify_at=None)


def test_concurrent_approvals_create_a_single_entry(engine):
    from sqlmodel import Session

    with Session(engine) as setup:
        user = UserDirectory(setup).create_for_chat(3030, display_name="C")
        proposal = TenantRepository(setup, user.id).create_proposal(
            category=ChronicleCategory.KEY_DECISIONS, title="t", summary="s"
        )
        user_id, proposal_id = user.id, proposal.id

    with Session(engine) as s1, Session(engine) as s2:
        repo1, repo2 = TenantRepository(s1, user_id), TenantRepository(s2, user_id)
        repo1.get_proposal(proposal_id)
        repo2.get_proposal(proposal_id)
        repo1.approve_proposal(proposal_id)
        with pytest.raises(ValueError):
            repo2.approve_proposal(proposal_id)

    with Session(engine) as check:
        assert len(TenantRepository(check, user_id).list_chronicle()) == 1


def test_chronicle_entry_proposal_id_is_unique(session):
    from sqlalchemy.exc import IntegrityError

    from personal_sparring.domain.models import ChronicleEntry

    user = UserDirectory(session).create_for_chat(4040, display_name="D")
    for _ in range(2):
        session.add(
            ChronicleEntry(
                user_id=user.id,
                category=ChronicleCategory.KEY_DECISIONS,
                title="t",
                summary="s",
                proposal_id="same-proposal",
            )
        )
    with pytest.raises(IntegrityError):
        session.commit()

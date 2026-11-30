"""Shared fixtures. Synthetic personas only — never real profile data."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from sqlmodel import Session

from personal_sparring.config import Settings
from personal_sparring.persistence.db import init_db, make_engine

TEST_SECRET = "test-webhook-secret-0123456789"
ALLOWED_CHAT = 1001
OTHER_ALLOWED_CHAT = 1002


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        webhook_secret=TEST_SECRET,
        allowed_chat_ids=f"{ALLOWED_CHAT},{OTHER_ALLOWED_CHAT}",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        checkpoint_db_path=(tmp_path / "checkpoints.db").as_posix(),
        llm_provider="fake",
        enable_scheduler=False,
        n8n_outbound_webhook_url="http://n8n.test/webhook/outbound",
        n8n_outbound_secret="outbound-secret-0123456789",
    )


@pytest.fixture
def engine(settings):
    eng = make_engine(settings.database_url)
    init_db(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine) -> Iterator[Session]:
    with Session(engine) as s:
        yield s

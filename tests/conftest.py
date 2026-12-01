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


@pytest.fixture(autouse=True)
def _isolated_settings_env(monkeypatch):
    """Keep tests independent from the developer's environment.

    Importing litellm loads the working directory's `.env` into `os.environ`, so a local
    `.env` (e.g. with ANTHROPIC_API_KEY) would otherwise leak into `Settings`.
    """
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        webhook_secret=TEST_SECRET,
        allowed_chat_ids=f"{ALLOWED_CHAT},{OTHER_ALLOWED_CHAT}",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        checkpoint_db_path=(tmp_path / "checkpoints.db").as_posix(),
        llm_provider="fake",
        stt_provider="fake",  # never load a Whisper model in tests
        tts_provider="fake",  # never load a Piper voice in tests
        enable_scheduler=False,
        # Most graph tests exercise the Case A/B blocks on every turn; the conversation
        # style (the production default) is covered in test_conversation_mode.py.
        reply_style="structured",
        # Memory distillation adds LLM calls after a turn: covered in test_memory.py.
        memory_every_messages=0,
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


@pytest.fixture
def make(engine, settings):
    """Factory for a graph `Harness` driven by a scripted `FakeLLM`."""
    from personal_sparring.llm.base import FakeLLM
    from tests.graph_support import Harness

    def factory(script: dict | None = None, llm=None, clock=None) -> Harness:
        return Harness(engine, settings, llm or FakeLLM(script or {}), clock=clock)

    return factory


@pytest.fixture
def graph_logs():
    """Records emitted on the `personal_sparring.graph` logger (propagation is off)."""
    import logging

    from tests.graph_support import ListHandler

    logger = logging.getLogger("personal_sparring.graph")
    handler = ListHandler()
    previous = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler.records
    logger.removeHandler(handler)
    logger.setLevel(previous)

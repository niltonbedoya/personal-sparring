"""FastAPI application factory.

Webhooks answer 200 immediately and process the turn in a background task; the reply is
delivered through the outbound notifier (n8n -> Telegram). When `ENABLE_SCHEDULER` is true,
the lifespan runs the reminder poll and the weekly digest (APScheduler, single worker).
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy import Engine
from sqlmodel import Session

from personal_sparring.api.schemas import (
    Accepted,
    InboundCallback,
    InboundMessage,
    InboundUnsupported,
)
from personal_sparring.api.security import WebhookSecretMiddleware, ensure_chat_allowed
from personal_sparring.config import Settings
from personal_sparring.graph.builder import GraphRunner, build_graph, make_checkpointer
from personal_sparring.graph.state import GraphDeps
from personal_sparring.llm.base import LLMClient
from personal_sparring.llm.factory import build_llm
from personal_sparring.notifier import DeliveryError, N8nNotifier, Notifier, OutboundMessage
from personal_sparring.observability.logging import configure_logging, log_event
from personal_sparring.persistence.db import init_db, make_engine
from personal_sparring.scheduler.jobs import build_scheduler
from personal_sparring.service import ConversationService

logger = logging.getLogger("personal_sparring.api")


class DisabledNotifier:
    """Used when n8n outbound is not configured: every send fails explicitly."""

    def send(self, message: OutboundMessage) -> None:
        raise DeliveryError("outbound delivery not configured")


def build_notifier(settings: Settings) -> Notifier:
    if settings.n8n_outbound_webhook_url and settings.n8n_outbound_secret:
        return N8nNotifier(
            url=settings.n8n_outbound_webhook_url,
            secret=settings.n8n_outbound_secret.get_secret_value(),
            timeout=settings.outbound_timeout_seconds,
        )
    log_event(logger, "outbound.disabled", level=logging.WARNING)
    return DisabledNotifier()


@dataclass
class Container:
    settings: Settings
    engine: Engine
    llm: LLMClient
    notifier: Notifier
    runner: GraphRunner
    service: ConversationService


def create_app(
    settings: Settings,
    *,
    llm: LLMClient | None = None,
    notifier: Notifier | None = None,
    checkpointer: str | None = None,
) -> FastAPI:
    configure_logging(settings.log_level)
    engine = make_engine(settings.database_url)
    init_db(engine)

    llm = llm or build_llm(settings)
    notifier = notifier or build_notifier(settings)
    deps = GraphDeps(llm=llm, session_factory=lambda: Session(engine), settings=settings)
    runner = GraphRunner(
        build_graph(deps, make_checkpointer(checkpointer or settings.checkpoint_db_path))
    )
    service = ConversationService(
        engine=engine, runner=runner, notifier=notifier, settings=settings
    )
    container = Container(settings, engine, llm, notifier, runner, service)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        scheduler = None
        if settings.enable_scheduler:
            scheduler = build_scheduler(
                session_factory=lambda: Session(engine), notifier=notifier, settings=settings
            )
            scheduler.start()
            log_event(logger, "scheduler.started", jobs=[job.id for job in scheduler.get_jobs()])
        app.state.scheduler = scheduler
        try:
            yield
        finally:
            if scheduler is not None:
                scheduler.shutdown(wait=True)
                log_event(logger, "scheduler.stopped")

    app = FastAPI(
        title="personal-sparring",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.container = container
    app.state.scheduler = None
    app.add_middleware(WebhookSecretMiddleware, secret=settings.webhook_secret.get_secret_value())

    @app.exception_handler(RequestValidationError)
    async def _invalid_payload(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        # Never echo the submitted payload (it may contain private text).
        return JSONResponse(status_code=422, content={"detail": "invalid payload"})

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok"}

    @app.post("/webhook/telegram", response_model=Accepted)
    def telegram_webhook(payload: InboundMessage, background: BackgroundTasks) -> Accepted:
        ensure_chat_allowed(payload.chat_id, settings)
        if not service.register_inbound(payload.update_id, payload.chat_id, "message"):
            return Accepted(status="duplicate")
        background.add_task(service.handle_message, payload)
        return Accepted(status="accepted")

    @app.post("/webhook/callback", response_model=Accepted)
    def callback_webhook(payload: InboundCallback, background: BackgroundTasks) -> Accepted:
        ensure_chat_allowed(payload.chat_id, settings)
        if not service.register_inbound(payload.update_id, payload.chat_id, "callback"):
            return Accepted(status="duplicate")
        background.add_task(service.handle_callback, payload)
        return Accepted(status="accepted")

    @app.post("/webhook/unsupported", response_model=Accepted)
    def unsupported_webhook(payload: InboundUnsupported, background: BackgroundTasks) -> Accepted:
        ensure_chat_allowed(payload.chat_id, settings)
        if not service.register_inbound(payload.update_id, payload.chat_id, "unsupported"):
            return Accepted(status="duplicate")
        background.add_task(service.handle_unsupported, payload)
        return Accepted(status="accepted")

    return app

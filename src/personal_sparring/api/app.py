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
from pydantic import ValidationError
from sqlalchemy import Engine
from sqlmodel import Session
from starlette.concurrency import run_in_threadpool

from personal_sparring.api.schemas import (
    Accepted,
    InboundCallback,
    InboundMessage,
    InboundUnsupported,
    InboundVoice,
)
from personal_sparring.api.security import WebhookSecretMiddleware, ensure_chat_allowed
from personal_sparring.api.voice_form import InvalidForm, PayloadTooLarge, read_voice_form
from personal_sparring.config import Settings
from personal_sparring.consolidation import MemoryConsolidator
from personal_sparring.graph.builder import GraphRunner, build_graph, make_checkpointer
from personal_sparring.graph.state import GraphDeps
from personal_sparring.llm.base import LLMClient
from personal_sparring.llm.factory import build_llm
from personal_sparring.notifier import DeliveryError, N8nNotifier, Notifier, OutboundMessage
from personal_sparring.observability.logging import configure_logging, log_event
from personal_sparring.persistence.db import init_db, make_engine
from personal_sparring.scheduler.jobs import build_scheduler
from personal_sparring.service import ConversationService
from personal_sparring.stt.base import Transcriber
from personal_sparring.stt.factory import build_transcriber
from personal_sparring.tts.base import Synthesizer
from personal_sparring.tts.factory import build_synthesizer
from personal_sparring.voice_sender import TelegramVoiceSender, VoiceSender

logger = logging.getLogger("personal_sparring.api")

# Telegram's Bot API serves files up to 20 MB, so n8n never forwards more than that.
TELEGRAM_FILE_LIMIT = 20 * 1024 * 1024
MULTIPART_OVERHEAD = 1024 * 1024


def voice_body_limit(settings: Settings) -> int:
    """Hard cap for the voice request body. Audio beyond `VOICE_MAX_BYTES` is drained
    without buffering (so the user still gets the "too long" reply), up to this cap."""
    return max(settings.voice_max_bytes, TELEGRAM_FILE_LIMIT) + MULTIPART_OVERHEAD


def _invalid_payload() -> JSONResponse:
    # Never echo the submitted payload (it may contain private text).
    return JSONResponse(status_code=422, content={"detail": "invalid payload"})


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


def build_voice_sender(settings: Settings) -> VoiceSender | None:
    """Voice notes are sent by the API only when the bot token is configured."""
    if settings.telegram_bot_token is None:
        return None
    return TelegramVoiceSender(token=settings.telegram_bot_token.get_secret_value())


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
    transcriber: Transcriber | None = None,
    synthesizer: Synthesizer | None = None,
    voice_sender: VoiceSender | None = None,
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
    transcriber = transcriber or build_transcriber(settings)
    synthesizer = synthesizer or build_synthesizer(settings)
    service = ConversationService(
        engine=engine,
        runner=runner,
        notifier=notifier,
        settings=settings,
        transcriber=transcriber,
        synthesizer=synthesizer,
        voice_sender=voice_sender or build_voice_sender(settings),
        memory=MemoryConsolidator(
            llm=llm,
            session_factory=lambda: Session(engine),
            every_messages=settings.memory_every_messages,
        ),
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
        for voice_engine in (transcriber, synthesizer):
            warm_up = getattr(voice_engine, "warm_up", None)
            if callable(warm_up):
                warm_up()  # background thread: never delays startup or /health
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
    async def _invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return _invalid_payload()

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

    @app.post("/webhook/voice", response_model=Accepted)
    async def voice_webhook(request: Request, background: BackgroundTasks) -> Any:
        limit = voice_body_limit(settings)
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            return JSONResponse(status_code=413, content={"detail": "payload too large"})
        try:
            form = await read_voice_form(
                request.headers.get("content-type", ""),
                request.stream(),
                max_audio_bytes=settings.voice_max_bytes,
                max_body_bytes=limit,
            )
            payload = InboundVoice.model_validate(form.fields)
        except PayloadTooLarge:
            return JSONResponse(status_code=413, content={"detail": "payload too large"})
        except (InvalidForm, ValidationError):
            return _invalid_payload()
        ensure_chat_allowed(payload.chat_id, settings)
        registered = await run_in_threadpool(
            service.register_inbound, payload.update_id, payload.chat_id, "voice"
        )
        if not registered:
            return Accepted(status="duplicate")
        if payload.duration > settings.voice_max_seconds:
            background.add_task(service.reject_voice, payload, reason="duration")
        elif form.over_limit:
            background.add_task(service.reject_voice, payload, reason="size")
        elif not service.reserve_voice_slot():
            background.add_task(service.reject_voice_busy, payload)
        else:
            # Sync task: runs in the threadpool, off the event loop.
            background.add_task(service.handle_voice, payload, form.audio)
        return Accepted(status="accepted")

    @app.post("/webhook/unsupported", response_model=Accepted)
    def unsupported_webhook(payload: InboundUnsupported, background: BackgroundTasks) -> Accepted:
        ensure_chat_allowed(payload.chat_id, settings)
        if not service.register_inbound(payload.update_id, payload.chat_id, "unsupported"):
            return Accepted(status="duplicate")
        background.add_task(service.handle_unsupported, payload)
        return Accepted(status="accepted")

    return app

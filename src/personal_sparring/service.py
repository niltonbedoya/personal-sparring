"""Application layer: turns inbound webhook payloads into graph runs and outbound replies."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict

from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from personal_sparring.api.schemas import InboundCallback, InboundMessage, InboundUnsupported
from personal_sparring.config import Settings
from personal_sparring.domain.models import ConversationState, InboundEvent
from personal_sparring.graph.builder import FALLBACK_REPLY, GraphRunner
from personal_sparring.graph.replies import UNSUPPORTED_MESSAGE_REPLY
from personal_sparring.graph.state import ONBOARDING_INPUT_NODE
from personal_sparring.notifier import Button, DeliveryError, Notifier, OutboundMessage
from personal_sparring.observability.logging import hash_user_id, log_event
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory

logger = logging.getLogger("personal_sparring.service")


class ConversationService:
    def __init__(
        self, *, engine: Engine, runner: GraphRunner, notifier: Notifier, settings: Settings
    ) -> None:
        self.engine = engine
        self.runner = runner
        self.notifier = notifier
        self.settings = settings
        self._locks: defaultdict[int, threading.Lock] = defaultdict(threading.Lock)
        self._locks_guard = threading.Lock()

    def _lock_for(self, chat_id: int) -> threading.Lock:
        with self._locks_guard:
            return self._locks[chat_id]

    # ------------------------------------------------------------ idempotency
    def register_inbound(self, update_id: int, chat_id: int, kind: str) -> bool:
        """Record an update id; False when it was already processed (webhook retry)."""
        with Session(self.engine) as session:
            session.add(InboundEvent(update_id=update_id, chat_id=chat_id, kind=kind))
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                log_event(logger, "inbound.duplicate", kind=kind)
                return False
        return True

    # ------------------------------------------------------------------ turns
    def handle_message(self, payload: InboundMessage) -> None:
        self._turn(
            chat_id=payload.chat_id,
            update_id=payload.update_id,
            text=payload.text,
            from_name=payload.from_name or "",
        )

    def handle_callback(self, payload: InboundCallback) -> None:
        self._turn(
            chat_id=payload.chat_id,
            update_id=payload.update_id,
            text="",
            callback_data=payload.data,
        )

    def handle_unsupported(self, payload: InboundUnsupported) -> None:
        """S5: neither text nor voice. Deterministic reply, no LLM, nothing stored."""
        log_event(logger, "inbound.unsupported")
        self._deliver(
            OutboundMessage(
                chat_id=payload.chat_id,
                text=UNSUPPORTED_MESSAGE_REPLY,
                kind="reply",
                idempotency_key=f"reply:{payload.update_id}",
            ),
            user_id=None,
        )

    def _turn(
        self,
        *,
        chat_id: int,
        update_id: int,
        text: str,
        from_name: str = "",
        callback_data: str | None = None,
    ) -> None:
        user_id: str | None = None
        try:
            with self._lock_for(chat_id):
                with Session(self.engine) as session:
                    user = UserDirectory(session).get_or_create(
                        chat_id, display_name=from_name, timezone=self.settings.timezone
                    )
                    user_id = user.id
                    if text:
                        # While onboarding, free text answers the interview (D1 rule 3):
                        # profile data, not conversation, so it is tagged out of history.
                        onboarding = user.state == ConversationState.ONBOARDING
                        TenantRepository(session, user_id).add_log(
                            "user", text, node=ONBOARDING_INPUT_NODE if onboarding else None
                        )

                output = self.runner.run(
                    user_id=user_id, chat_id=chat_id, text=text, callback_data=callback_data
                )

                with Session(self.engine) as session:
                    TenantRepository(session, user_id).add_log(
                        "assistant", output.reply, node=output.log_node
                    )
            reply = output.reply
            buttons = [Button(**b) for b in output.buttons] or None
        except Exception as exc:  # noqa: BLE001 - never lose a turn silently
            # Only the exception type is logged: messages may embed private text.
            log_event(
                logger,
                "turn.failed",
                level=logging.ERROR,
                user=hash_user_id(user_id) if user_id else None,
                error_type=type(exc).__name__,
            )
            reply, buttons = FALLBACK_REPLY, None

        self._deliver(
            OutboundMessage(
                chat_id=chat_id,
                text=reply,
                kind="reply",
                idempotency_key=f"reply:{update_id}",
                buttons=buttons,
            ),
            user_id=user_id,
        )

    def _deliver(self, message: OutboundMessage, *, user_id: str | None) -> None:
        try:
            self.notifier.send(message)
        except DeliveryError as exc:
            log_event(
                logger,
                "reply.delivery_failed",
                level=logging.ERROR,
                user=hash_user_id(user_id) if user_id else None,
                reason=str(exc),
            )

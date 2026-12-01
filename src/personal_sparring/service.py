"""Application layer: turns inbound webhook payloads into graph runs and outbound replies."""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Literal

from sqlalchemy import Engine
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from personal_sparring.api.schemas import (
    InboundCallback,
    InboundMessage,
    InboundUnsupported,
    InboundVoice,
)
from personal_sparring.config import Settings
from personal_sparring.consolidation import MemoryConsolidator
from personal_sparring.domain.models import ConversationState, InboundEvent
from personal_sparring.graph.builder import FALLBACK_REPLY, GraphRunner
from personal_sparring.graph.replies import (
    UNSUPPORTED_MESSAGE_REPLY,
    VOICE_BUSY_REPLY,
    VOICE_NOT_UNDERSTOOD_REPLY,
    VOICE_UNAVAILABLE_REPLY,
    voice_echo,
    voice_too_long_reply,
)
from personal_sparring.graph.state import ONBOARDING_INPUT_NODE
from personal_sparring.notifier import Button, DeliveryError, Notifier, OutboundMessage
from personal_sparring.observability.logging import hash_user_id, log_event
from personal_sparring.persistence.repositories import TenantRepository, UserDirectory
from personal_sparring.stt.base import (
    AudioTooLongError,
    Transcriber,
    TranscriptionUnavailableError,
    UnavailableTranscriber,
)
from personal_sparring.tts.base import (
    SynthesisDisabledError,
    SynthesisUnavailableError,
    Synthesizer,
    UnavailableSynthesizer,
)
from personal_sparring.tts.text import speakable_text
from personal_sparring.voice_sender import VoiceSender, VoiceSendError

logger = logging.getLogger("personal_sparring.service")

InputMode = Literal["text", "voice"]
_QUIET_TTS_OUTCOMES = {"ok", "disabled"}


class SynthesisBusyError(RuntimeError):
    """A previous synthesis is still running (it timed out and cannot be interrupted)."""


def _start_synthesis(
    func: Callable[[str], bytes], text: str, timeout: float
) -> tuple[threading.Thread, bytes]:
    """Run `func(text)` in a daemon thread; TimeoutError when it takes longer than `timeout`.
    A stalled synthesis keeps running in the background (it cannot be interrupted) but never
    blocks the reply, and a daemon thread never blocks shutdown. The worker is returned so the
    caller can refuse new work while it is still alive."""
    result: dict[str, object] = {}

    def run() -> None:
        try:
            result["audio"] = func(text)
        except Exception as exc:  # noqa: BLE001 - re-raised in the caller's thread
            result["error"] = exc
        except BaseException as exc:  # noqa: BLE001 - never let SystemExit/KeyboardInterrupt out
            result["error"] = RuntimeError(f"synthesizer aborted: {type(exc).__name__}")

    worker = threading.Thread(target=run, name="tts-synthesis", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        return worker, b""
    if "error" in result:
        raise result["error"]  # type: ignore[misc]
    return worker, result.get("audio", b"")  # type: ignore[return-value]


class ConversationService:
    def __init__(
        self,
        *,
        engine: Engine,
        runner: GraphRunner,
        notifier: Notifier,
        settings: Settings,
        transcriber: Transcriber | None = None,
        synthesizer: Synthesizer | None = None,
        voice_sender: VoiceSender | None = None,
        memory: MemoryConsolidator | None = None,
    ) -> None:
        self.engine = engine
        self.runner = runner
        self.notifier = notifier
        self.settings = settings
        self.transcriber = transcriber or UnavailableTranscriber()
        self.synthesizer = synthesizer or UnavailableSynthesizer()
        # Set when the API sends spoken replies as Telegram voice notes itself.
        self.voice_sender = voice_sender
        # Structured memory (S18): distilled after the reply is delivered, never before.
        self.memory = memory
        # Re-entrant: a voice turn holds its chat's lock from transcription to delivery.
        self._locks: defaultdict[int, threading.RLock] = defaultdict(threading.RLock)
        self._locks_guard = threading.Lock()
        self._voice_pending = 0
        self._voice_guard = threading.Lock()
        # At most one synthesis at a time; a stalled one makes later turns text-only.
        self._tts_guard = threading.Lock()
        self._tts_worker: threading.Thread | None = None

    def _lock_for(self, chat_id: int) -> threading.RLock:
        with self._locks_guard:
            return self._locks[chat_id]

    # ------------------------------------------------------------ voice queue
    def reserve_voice_slot(self) -> bool:
        """Claim one of `VOICE_MAX_PENDING` slots (waiting or transcribing). False when
        full: the caller answers "busy" instead of parking another worker thread."""
        with self._voice_guard:
            if self._voice_pending >= self.settings.voice_max_pending:
                return False
            self._voice_pending += 1
            return True

    def _release_voice_slot(self) -> None:
        with self._voice_guard:
            self._voice_pending -= 1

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

    def handle_voice(self, payload: InboundVoice, audio: bytes) -> None:
        """S2: transcribe locally, then run the transcript through the text turn.

        Needs a slot from `reserve_voice_slot` (released here). The chat's turn lock is held
        from transcription to delivery, so a text sent after the note is answered after it.
        The audio only lives in memory for this call; logs carry sizes and timings only.
        """
        try:
            with self._lock_for(payload.chat_id):
                self._voice_turn(payload, audio)
        finally:
            self._release_voice_slot()

    def reject_voice_busy(self, payload: InboundVoice) -> None:
        log_event(logger, "voice.rejected", reason="busy", duration_s=payload.duration)
        self._deliver_fixed(
            payload.chat_id, payload.update_id, VOICE_BUSY_REPLY, input_mode="voice"
        )

    def _voice_turn(self, payload: InboundVoice, audio: bytes) -> None:
        started = time.perf_counter()
        outcome, transcript = "ok", ""
        try:
            transcript = self.transcriber.transcribe(audio, mime_type=payload.mime_type).strip()
            if not transcript:
                outcome = "empty"
        except TranscriptionUnavailableError:
            outcome = "unavailable"
        except AudioTooLongError:
            outcome = "too_long"
        except Exception:  # noqa: BLE001 - corrupt audio or engine crash: never silent
            outcome = "failed"
        log_event(
            logger,
            "voice.transcription",
            level=logging.INFO if outcome == "ok" else logging.WARNING,
            duration_s=payload.duration,
            bytes=len(audio),
            transcription_seconds=round(time.perf_counter() - started, 2),
            transcript_chars=len(transcript),
            outcome=outcome,
        )
        if outcome != "ok":
            reply = {
                "unavailable": VOICE_UNAVAILABLE_REPLY,
                "too_long": voice_too_long_reply(self.settings.voice_max_seconds),
            }.get(outcome, VOICE_NOT_UNDERSTOOD_REPLY)
            self._deliver_fixed(payload.chat_id, payload.update_id, reply, input_mode="voice")
            return
        self._turn(
            chat_id=payload.chat_id,
            update_id=payload.update_id,
            text=transcript,
            from_name=payload.from_name or "",
            input_mode="voice",
            echo=voice_echo(transcript),
        )

    def reject_voice(self, payload: InboundVoice, *, reason: str) -> None:
        """Over-duration / over-size note: short reply, never transcribed."""
        log_event(logger, "voice.rejected", reason=reason, duration_s=payload.duration)
        self._deliver_fixed(
            payload.chat_id,
            payload.update_id,
            voice_too_long_reply(self.settings.voice_max_seconds),
            input_mode="voice",
        )

    def handle_unsupported(self, payload: InboundUnsupported) -> None:
        """S5: neither text nor voice. Deterministic reply, no LLM, nothing stored."""
        log_event(logger, "inbound.unsupported")
        self._deliver_fixed(payload.chat_id, payload.update_id, UNSUPPORTED_MESSAGE_REPLY)

    def _deliver_fixed(
        self, chat_id: int, update_id: int, text: str, *, input_mode: InputMode = "text"
    ) -> None:
        self._deliver(
            OutboundMessage(
                chat_id=chat_id,
                text=text,
                kind="reply",
                idempotency_key=f"reply:{update_id}",
                input_mode=input_mode,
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
        input_mode: InputMode = "text",
        echo: str | None = None,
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

        # S3: a voice turn is answered with audio too. Synthesized before the echo is
        # prepended, so the echo is shown but never spoken.
        audio = self._speak(reply) if input_mode == "voice" else None
        if audio is not None and self.voice_sender is not None:
            # Voice note first (sent directly), then the text through n8n without audio.
            self._send_voice_note(chat_id, audio, user_id=user_id)
            audio = None
        if echo:
            # Only the outbound text carries the echo; the stored reply stays unchanged.
            reply = f"{echo}\n\n{reply}"
        self._deliver(
            OutboundMessage(
                chat_id=chat_id,
                text=reply,
                kind="reply",
                idempotency_key=f"reply:{update_id}",
                buttons=buttons,
                input_mode=input_mode,
                audio_base64=base64.b64encode(audio).decode("ascii") if audio else None,
            ),
            user_id=user_id,
        )
        if self.memory is not None and user_id is not None:
            # Under the chat lock, so two turns never distill the same messages.
            with self._lock_for(chat_id):
                self.memory.maybe_consolidate(user_id)

    def _synthesize(self, spoken: str) -> bytes:
        """Synthesize with `TTS_TIMEOUT_SECONDS`. Raises SynthesisBusyError without waiting
        while an earlier synthesis is still running, so a stalled engine never stacks up
        threads or delays later replies."""
        with self._tts_guard:
            if self._tts_worker is not None and self._tts_worker.is_alive():
                raise SynthesisBusyError("previous synthesis still running")
            worker, audio = _start_synthesis(
                self.synthesizer.synthesize, spoken, self.settings.tts_timeout_seconds
            )
            self._tts_worker = worker
        if worker.is_alive():
            raise TimeoutError("synthesis timed out")
        return audio

    def _send_voice_note(self, chat_id: int, audio: bytes, *, user_id: str | None) -> None:
        """Never raises: if Telegram refuses the voice note, the text still goes out."""
        assert self.voice_sender is not None
        started = time.perf_counter()
        outcome, error_type, reason = "ok", None, None
        try:
            self.voice_sender.send_voice(chat_id, audio)
        except Exception as exc:  # noqa: BLE001 - delivery problem: degrade to text
            outcome, error_type = "failed", type(exc).__name__
            # VoiceSendError messages are built without the token (HTTP status or error
            # type); any other message could embed private text and is not logged.
            reason = str(exc) if isinstance(exc, VoiceSendError) else None
        log_event(
            logger,
            "voice.delivery",
            level=logging.INFO if outcome == "ok" else logging.WARNING,
            user=hash_user_id(user_id) if user_id else None,
            bytes=len(audio),
            seconds=round(time.perf_counter() - started, 2),
            outcome=outcome,
            error_type=error_type,
            reason=reason,
        )

    def _speak(self, reply: str) -> bytes | None:
        """Spoken reply as audio bytes (MP3, or OGG/Opus for voice notes), or None (text-only)
        when there is nothing to say or synthesis is disabled, unavailable, failing or too slow.
        Never raises; every outcome is logged with sizes and timings only (no text, no audio)."""
        spoken, truncated = speakable_text(reply, max_chars=self.settings.tts_max_chars)
        started = time.perf_counter()
        audio = b""
        outcome = "ok"
        if not spoken:
            outcome = "empty"
        else:
            try:
                audio = self._synthesize(spoken)
            except SynthesisDisabledError:
                outcome = "disabled"
            except SynthesisUnavailableError:
                outcome = "unavailable"
            except SynthesisBusyError:
                outcome = "busy"
            except TimeoutError:
                outcome = "timeout"
            except Exception:  # noqa: BLE001 - engine crash: fall back to text, never silent
                outcome = "failed"
            if outcome == "ok" and not audio:
                outcome = "failed"
        log_event(
            logger,
            "tts.synthesis",
            level=logging.INFO if outcome in _QUIET_TTS_OUTCOMES else logging.WARNING,
            reply_chars=len(reply),
            spoken_chars=len(spoken),
            truncated=truncated,
            synthesis_seconds=round(time.perf_counter() - started, 2),
            bytes=len(audio) if outcome == "ok" else 0,
            outcome=outcome,
        )
        return audio if outcome == "ok" else None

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

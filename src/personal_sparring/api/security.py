"""Webhook authentication and chat whitelist.

- `WebhookSecretMiddleware`: pure ASGI middleware; every path under `/webhook` requires a
  valid `X-Webhook-Secret` header (constant-time comparison). Responses never echo input.
- `ensure_chat_allowed`: strict `ALLOWED_CHAT_IDS` whitelist (generic 403).
"""

from __future__ import annotations

import hmac
import json
import logging

from fastapi import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from personal_sparring.config import Settings
from personal_sparring.observability.logging import log_event

logger = logging.getLogger("personal_sparring.security")

SECRET_HEADER = b"x-webhook-secret"


class WebhookSecretMiddleware:
    def __init__(self, app: ASGIApp, *, secret: str, protected_prefix: str = "/webhook") -> None:
        if len(secret) < 16:
            raise ValueError("webhook secret too short")
        self.app = app
        self._secret = secret.encode("utf-8")
        self._prefix = protected_prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket") or not _route_path(scope).startswith(
            self._prefix
        ):
            await self.app(scope, receive, send)
            return

        if scope["type"] == "websocket":
            # Webhooks are HTTP only: fail closed for any other protocol under the prefix.
            await send({"type": "websocket.close", "code": 1008})
            return

        provided = b""
        for name, value in scope.get("headers", []):
            if name.lower() == SECRET_HEADER:
                provided = value
                break

        if not hmac.compare_digest(provided, self._secret):
            log_event(logger, "security.webhook_rejected", path=scope["path"], reason="bad_secret")
            await _send_json(send, 401, {"detail": "unauthorized"})
            return

        await self.app(scope, receive, send)


def _route_path(scope: Scope) -> str:
    """Path as the router sees it (servers may prepend `root_path` to `scope["path"]`)."""
    path: str = scope["path"]
    root_path: str = scope.get("root_path", "")
    if root_path and path.startswith(root_path):
        return path[len(root_path) :] or "/"
    return path


async def _send_json(send: Send, status: int, body: dict[str, str]) -> None:
    payload = json.dumps(body).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(payload)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": payload})


def ensure_chat_allowed(chat_id: int, settings: Settings) -> None:
    if chat_id not in settings.allowed_chat_ids:
        log_event(logger, "security.chat_rejected", reason="not_whitelisted")
        raise HTTPException(status_code=403, detail="forbidden")

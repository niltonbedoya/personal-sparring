"""Webhook authentication (X-Webhook-Secret) and chat whitelist (OWASP A01/A07)."""

from __future__ import annotations

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from personal_sparring.api.security import WebhookSecretMiddleware, ensure_chat_allowed
from tests.conftest import ALLOWED_CHAT, TEST_SECRET


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.add_middleware(WebhookSecretMiddleware, secret=TEST_SECRET)

    @app.post("/webhook/ping")
    def ping() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return TestClient(app)


def test_webhook_without_secret_is_rejected(client):
    response = client.post("/webhook/ping")
    assert response.status_code == 401
    assert response.json() == {"detail": "unauthorized"}


def test_webhook_with_wrong_secret_is_rejected(client):
    response = client.post("/webhook/ping", headers={"X-Webhook-Secret": "wrong-secret-value-123"})
    assert response.status_code == 401


def test_webhook_with_valid_secret_is_accepted(client):
    response = client.post("/webhook/ping", headers={"X-Webhook-Secret": TEST_SECRET})
    assert response.status_code == 200


def test_secret_check_is_case_sensitive(client):
    response = client.post("/webhook/ping", headers={"X-Webhook-Secret": TEST_SECRET.upper()})
    assert response.status_code == 401


def test_health_endpoint_is_not_protected(client):
    assert client.get("/health").status_code == 200


def test_rejection_does_not_echo_submitted_secret(client):
    response = client.post("/webhook/ping", headers={"X-Webhook-Secret": "leak-me-please-123456"})
    assert "leak-me-please" not in response.text


def test_allowed_chat_passes_whitelist(settings):
    ensure_chat_allowed(ALLOWED_CHAT, settings)


def test_unknown_chat_is_forbidden(settings):
    with pytest.raises(HTTPException) as exc:
        ensure_chat_allowed(999999, settings)
    assert exc.value.status_code == 403
    assert exc.value.detail == "forbidden"

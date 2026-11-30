"""ASGI entry point: `uvicorn --factory personal_sparring.main:build`."""

from __future__ import annotations

from fastapi import FastAPI

from personal_sparring.api.app import create_app
from personal_sparring.config import get_settings


def build() -> FastAPI:
    return create_app(get_settings())

"""Image invariants for voice: the Whisper model is baked at build time, runtime is offline."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")


def env_value(name: str) -> str:
    match = re.search(rf"\b{name}=(\S+)", DOCKERFILE)
    assert match, name
    return match.group(1)


def test_model_is_downloaded_at_build_time_into_the_model_dir():
    assert "ARG WHISPER_MODEL=small" in DOCKERFILE
    assert env_value("WHISPER_MODEL_DIR") == "/opt/whisper-models"
    assert "download_model(name, output_dir=os.path.join(os.environ['WHISPER_MODEL_DIR']" in (
        DOCKERFILE
    )
    # Baked before the source is copied, so code changes reuse the model layer.
    assert DOCKERFILE.index("download_model") < DOCKERFILE.index("COPY src ./src")


def test_runtime_is_offline_read_only_and_non_root():
    assert env_value("HF_HUB_OFFLINE") == "1"
    assert "USER sparring" in DOCKERFILE
    assert "read_only: true" in COMPOSE
    assert "WHISPER_MODEL_DIR: /opt/whisper-models" in COMPOSE
    assert 'HF_HUB_OFFLINE: "1"' in COMPOSE
    # The model must not live under the data volume, which would hide it.
    assert not env_value("WHISPER_MODEL_DIR").startswith("/app/data")

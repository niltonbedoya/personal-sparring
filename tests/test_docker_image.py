"""Image invariants: models baked into a base image, runtime offline, code layered on top."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")
BASE_FILE = ROOT / "Dockerfile.base"
BASE = BASE_FILE.read_text(encoding="utf-8") if BASE_FILE.exists() else ""
COMPOSE = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")


def env_value(dockerfile: str, name: str) -> str:
    match = re.search(rf"\b{name}=(\S+)", dockerfile)
    assert match, name
    return match.group(1)


def test_model_is_downloaded_into_the_base_image():
    assert "ARG WHISPER_MODEL=small" in BASE
    assert env_value(BASE, "WHISPER_MODEL_DIR") == "/opt/whisper-models"
    assert "download_model(name, output_dir=os.path.join(os.environ['WHISPER_MODEL_DIR']" in BASE


def test_piper_voice_is_baked_into_the_base_image_and_readable():
    assert "ARG PIPER_VOICE=es_ES-davefx-medium" in BASE
    assert env_value(BASE, "PIPER_VOICE_DIR") == "/opt/piper-voices"
    assert '-m piper.download_voices --data-dir "$PIPER_VOICE_DIR" "$PIPER_VOICE"' in BASE
    assert 'chmod -R a+rX "$PIPER_VOICE_DIR"' in BASE
    assert not env_value(BASE, "PIPER_VOICE_DIR").startswith("/app/data")


def test_base_holds_dependencies_but_neither_code_nor_readme():
    # README.md is not an input of the base: editing it must never re-download ~2 GB.
    assert "COPY pyproject.toml uv.lock ./" in BASE
    assert "RUN uv sync --locked --no-dev --no-install-project" in BASE
    instructions = "\n".join(
        line for line in BASE.splitlines() if not line.lstrip().startswith("#")
    )
    assert "README" not in instructions
    assert "COPY src" not in instructions


def test_app_image_builds_from_the_base_and_downloads_no_models():
    assert "ARG BASE_IMAGE=personal-sparring-base:local" in DOCKERFILE
    assert re.search(r"^FROM \$\{BASE_IMAGE\}\s*$", DOCKERFILE, re.MULTILINE)
    assert "FROM python" not in DOCKERFILE
    assert "download_model" not in DOCKERFILE
    assert "piper.download_voices" not in DOCKERFILE
    assert "COPY pyproject.toml uv.lock ./" in DOCKERFILE
    assert "COPY README.md ./" in DOCKERFILE
    assert DOCKERFILE.index("COPY src ./src") < DOCKERFILE.index("RUN uv sync --locked --no-dev\n")
    # The dependency delta installs before the code, so code-only deploys reuse that layer.
    delta = "RUN uv sync --locked --no-dev --no-install-project"
    assert DOCKERFILE.index(delta) < DOCKERFILE.index("COPY src ./src")


def test_runtime_is_offline_read_only_and_non_root():
    assert env_value(BASE, "HF_HUB_OFFLINE") == "1"
    assert "USER sparring" in DOCKERFILE
    assert "read_only: true" in COMPOSE
    assert "WHISPER_MODEL_DIR: /opt/whisper-models" in COMPOSE
    assert 'HF_HUB_OFFLINE: "1"' in COMPOSE
    # The model must not live under the data volume, which would hide it.
    assert not env_value(BASE, "WHISPER_MODEL_DIR").startswith("/app/data")


def test_compose_runs_the_image_that_deploy_builds():
    # scripts/deploy.sh builds `personal-sparring:local` from `.` and starts it with
    # `--no-build`: compose must point at that exact tag and plain build context.
    assert re.search(r"^\s+build: \.\s*$", COMPOSE, re.MULTILINE)
    assert re.search(r"^\s+image: personal-sparring:local\s*$", COMPOSE, re.MULTILINE)
    assert "dockerfile:" not in COMPOSE and "args:" not in COMPOSE and "target:" not in COMPOSE

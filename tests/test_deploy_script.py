"""CD script guard rails (run on POSIX shells only)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "deploy.sh"

pytestmark = pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="POSIX bash required"
)


@pytest.mark.parametrize("bad_dir", [".", "..", "apps", "/abs/path", "apps/../x", "apps/it's"])
def test_unsafe_deploy_dir_is_refused_before_any_remote_call(tmp_path, bad_dir):
    marker = tmp_path / "ssh-called"
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    for tool in ("ssh", "git", "gh"):
        stub = stub_dir / tool
        stub.write_text(f"#!/bin/sh\ntouch {marker}\n")
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{stub_dir}:{os.environ['PATH']}"}
    env.update({"DEPLOY_HOST": "user@host", "DEPLOY_DIR": bad_dir})
    result = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert not marker.exists()


def _stub(stub_dir: Path, name: str, body: str) -> None:
    stub = stub_dir / name
    stub.write_text(f"#!/bin/sh\n{body}\n")
    stub.chmod(0o755)


BASE_DOCKERFILE = "FROM python:3.12-slim\n"
BASE_TAG = "personal-sparring-base:" + hashlib.sha256(BASE_DOCKERFILE.encode()).hexdigest()[:12]


def run_deploy(
    tmp_path,
    *,
    base_present: bool,
    inspect_answer: str | None = None,
    extra_env: dict[str, str] | None = None,
    base_dockerfile: str = BASE_DOCKERFILE,
    path: str | None = None,
):
    """Run deploy.sh with stubbed ssh/git/gh; returns (result, remote commands)."""
    ssh_log = tmp_path / "ssh.log"
    ssh_log.touch()
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    answer = inspect_answer or ("present" if base_present else "missing")
    _stub(
        stub_dir,
        "ssh",
        f'echo "$*" >> {ssh_log}; cat > /dev/null; '
        f'case "$*" in *"docker image inspect"*) echo {answer};; esac; exit 0',
    )
    _stub(
        stub_dir,
        "git",
        'case "$1" in rev-parse) echo 0123456789abcdef0123456789abcdef01234567;; '
        f"archive) printf tar;; show) printf '%s' '{base_dockerfile}';; esac",
    )
    _stub(stub_dir, "gh", "echo success")
    env = {**os.environ, "PATH": f"{stub_dir}:{os.environ['PATH']}"}
    if path is not None:
        env["PATH"] = f"{stub_dir}:{path}"
    env.update({"DEPLOY_HOST": "user@host", "DEPLOY_DIR": "apps/personal-sparring"})
    env.pop("DEPLOY_BUILD_BASE", None)
    env.update(extra_env or {})
    result = subprocess.run(
        [shutil.which("bash"), str(SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
    )
    return result, ssh_log.read_text()


def test_deploy_builds_with_the_classic_builder_and_starts_without_rebuilding(tmp_path):
    # BuildKit does not reuse the classic builder's cache, so `compose up --build` re-downloaded
    # the Whisper model and Piper voice on every deploy (and hung the server's Wi-Fi driver).
    result, commands = run_deploy(tmp_path, base_present=True)
    assert result.returncode == 0, result.stderr
    assert "docker compose up -d --no-build --remove-orphans" in commands
    assert "up -d --build" not in commands
    # Started only after a successful build of that exact image, in the same remote command.
    assert re.search(
        r"DOCKER_BUILDKIT=0 docker build --build-arg BASE_IMAGE='?personal-sparring-base:"
        r"[0-9a-f]{12}'? -t personal-sparring:local \. &&\s+"
        r"API_PORT=\S+ docker compose up -d --no-build",
        commands,
    )


def test_deploy_reuses_the_base_image_tagged_with_the_hash_of_its_dockerfile(tmp_path):
    result, commands = run_deploy(tmp_path, base_present=True)
    assert result.returncode == 0, result.stderr
    assert f"docker image inspect '{BASE_TAG}'" in commands
    assert f"--build-arg BASE_IMAGE='{BASE_TAG}'" in commands
    # The base (dependencies and models, ~2 GB to download) is not rebuilt.
    assert "Dockerfile.base" not in commands


def test_missing_base_stops_before_touching_the_server(tmp_path):
    result, commands = run_deploy(tmp_path, base_present=False)
    assert result.returncode == 4
    assert BASE_TAG in result.stderr
    assert "DEPLOY_BUILD_BASE=1" in result.stderr
    assert "~2 GB" in result.stderr
    # Only the read-only check reached the server: nothing wiped, built or restarted.
    assert "rm -rf" not in commands
    assert "docker build" not in commands
    assert "docker compose" not in commands


def test_missing_base_is_built_only_when_explicitly_requested(tmp_path):
    result, commands = run_deploy(
        tmp_path, base_present=False, extra_env={"DEPLOY_BUILD_BASE": "1"}
    )
    assert result.returncode == 0, result.stderr
    assert re.search(
        rf"DOCKER_BUILDKIT=0 docker build -f Dockerfile\.base -t '{re.escape(BASE_TAG)}' \. &&\s+"
        r"DOCKER_BUILDKIT=0 docker build --build-arg BASE_IMAGE=",
        commands,
    )


def test_comment_only_edits_of_the_base_dockerfile_keep_its_tag(tmp_path):
    commented = "# Base image: explained differently now.\n" + BASE_DOCKERFILE + "\n  # indented\n"
    result, commands = run_deploy(tmp_path, base_present=True, base_dockerfile=commented)
    assert result.returncode == 0, result.stderr
    assert f"--build-arg BASE_IMAGE='{BASE_TAG}'" in commands


def test_unexpected_base_check_answer_stops_before_touching_the_server(tmp_path):
    result, commands = run_deploy(tmp_path, base_present=True, inspect_answer="Welcome banner")
    assert result.returncode == 1
    assert "could not check the base image" in result.stderr
    assert "rm -rf" not in commands
    assert "docker build" not in commands
    assert "docker compose" not in commands


@pytest.mark.skipif(shutil.which("sha256sum") is None, reason="the fake shasum wraps sha256sum")
def test_base_tag_uses_shasum_where_sha256sum_is_missing(tmp_path):
    # macOS ships `shasum` but not `sha256sum`.
    tools = tmp_path / "tools"
    tools.mkdir()
    for tool in ("grep", "cut", "cat"):
        (tools / tool).symlink_to(shutil.which(tool))
    _stub(tools, "shasum", f'[ "$1 $2" = "-a 256" ] && exec {shutil.which("sha256sum")}')
    result, commands = run_deploy(tmp_path, base_present=True, path=str(tools))
    assert result.returncode == 0, result.stderr
    assert f"--build-arg BASE_IMAGE='{BASE_TAG}'" in commands

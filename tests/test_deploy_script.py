"""CD script guard rails (run on POSIX shells only)."""

from __future__ import annotations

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


def test_deploy_builds_with_the_classic_builder_and_starts_without_rebuilding(tmp_path):
    # BuildKit does not reuse the classic builder's cache, so `compose up --build` re-downloaded
    # the Whisper model and Piper voice on every deploy (and hung the server's Wi-Fi driver).
    ssh_log = tmp_path / "ssh.log"
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    _stub(stub_dir, "ssh", f'echo "$*" >> {ssh_log}; cat > /dev/null; exit 0')
    _stub(
        stub_dir,
        "git",
        'case "$1" in rev-parse) echo 0123456789abcdef0123456789abcdef01234567;; '
        "archive) printf tar;; esac",
    )
    _stub(stub_dir, "gh", "echo success")
    env = {**os.environ, "PATH": f"{stub_dir}:{os.environ['PATH']}"}
    env.update({"DEPLOY_HOST": "user@host", "DEPLOY_DIR": "apps/personal-sparring"})
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL
    )
    assert result.returncode == 0, result.stderr
    commands = ssh_log.read_text()
    assert "DOCKER_BUILDKIT=0 docker build -t personal-sparring:local ." in commands
    assert "docker compose up -d --no-build --remove-orphans" in commands
    assert "up -d --build" not in commands
    # Started only after a successful build of that exact image, in the same remote command.
    assert re.search(
        r"docker build -t personal-sparring:local \. &&\s+"
        r"API_PORT=\S+ docker compose up -d --no-build",
        commands,
    )

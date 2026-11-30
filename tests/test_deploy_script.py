"""CD script guard rails (run on POSIX shells only)."""

from __future__ import annotations

import os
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

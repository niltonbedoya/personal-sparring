#!/usr/bin/env bash
# Continuous deployment to a Docker host over SSH.
#
# Deploys ONLY a commit whose CI run succeeded. The server keeps its own `.env` and an
# optional `docker-compose.override.yml` (server-specific networks); data lives in a named
# Docker volume, so redeploys never touch it.
#
# Usage:
#   DEPLOY_HOST=user@host scripts/deploy.sh [git-ref]      # default ref: origin/main
# Optional env:
#   DEPLOY_DIR   remote dir, relative to the SSH home (default: apps/personal-sparring)
#   API_PORT     host loopback port        (default: 8095)
set -euo pipefail

: "${DEPLOY_HOST:?set DEPLOY_HOST=user@host}"
DEPLOY_DIR="${DEPLOY_DIR:-apps/personal-sparring}"
API_PORT="${API_PORT:-8095}"
REF="${1:-origin/main}"

# Guard rails: the remote directory is wiped on every deploy, so it must be a dedicated,
# relative, at-least-two-level path with safe characters (never ".", "..", "apps", "/x").
if [[ ! "$DEPLOY_DIR" =~ ^[A-Za-z0-9_-][A-Za-z0-9._-]*(/[A-Za-z0-9_-][A-Za-z0-9._-]*)+$ ]] \
  || [[ "/$DEPLOY_DIR/" == */../* || "/$DEPLOY_DIR/" == */./* ]]; then
  echo "!! unsafe DEPLOY_DIR '${DEPLOY_DIR}'" >&2
  exit 2
fi
if [[ ! "$API_PORT" =~ ^[0-9]{2,5}$ ]]; then
  echo "!! invalid API_PORT '${API_PORT}'" >&2
  exit 2
fi

git fetch -q origin
SHA="$(git rev-parse "$REF")"
echo "==> Deploying ${SHA:0:12} to ${DEPLOY_HOST}:${DEPLOY_DIR}"

CI_STATUS="$(gh run list --commit "$SHA" --workflow CI --json conclusion --jq '.[0].conclusion // "missing"')"
if [[ "$CI_STATUS" != "success" ]]; then
  echo "!! CI is not green for ${SHA:0:12} (status: ${CI_STATUS}); refusing to deploy" >&2
  exit 1
fi

# Replace the code but keep .env and docker-compose.override.yml on the server.
# Only wipe a directory that is new/empty or was created by a previous deploy (REVISION).
ssh "$DEPLOY_HOST" "mkdir -p '$DEPLOY_DIR' && cd '$DEPLOY_DIR' && \
  if [ -n \"\$(ls -A | grep -vxE '\\.env|docker-compose\\.override\\.yml')\" ] && [ ! -f REVISION ]; then \
    echo 'refusing to wipe a directory not created by deploy.sh' >&2; exit 3; fi && \
  find . -mindepth 1 -maxdepth 1 ! -name .env ! -name docker-compose.override.yml -exec rm -rf {} +"
git archive --format=tar "$SHA" | ssh "$DEPLOY_HOST" "tar -x -C '$DEPLOY_DIR'"
ssh "$DEPLOY_HOST" "cd '$DEPLOY_DIR' && echo '$SHA' > REVISION && test -f .env || { echo 'missing .env on server' >&2; exit 1; }"

# Classic builder on purpose: BuildKit does not reuse the classic layer cache, so `compose up
# --build` re-downloaded the Whisper model and Piper voice (~550 MB) on every deploy. Those
# layers come before the code, so a code-only change reuses them and downloads nothing.
ssh "$DEPLOY_HOST" "cd '$DEPLOY_DIR' && DOCKER_BUILDKIT=0 docker build -t personal-sparring:local . &&   API_PORT='$API_PORT' docker compose up -d --no-build --remove-orphans"

echo "==> Waiting for health check"
ssh "$DEPLOY_HOST" "for i in \$(seq 1 30); do \
  curl -fsS http://127.0.0.1:${API_PORT}/health >/dev/null 2>&1 && echo healthy && exit 0; sleep 2; done; \
  docker logs --tail 50 personal-sparring-api >&2; exit 1"
echo "==> Deployed ${SHA:0:12}"

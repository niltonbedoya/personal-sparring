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
#   DEPLOY_BUILD_BASE=1  build the base image (dependencies + models, ~2 GB download) when
#                the server does not have it yet; without it the deploy stops untouched.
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

# The base image (Python, dependencies, Whisper model, Piper voice: ~2 GB to download) is
# tagged with the hash of Dockerfile.base without comments or blank lines, so code, README
# and comment edits reuse it. A missing base is built only on explicit request: a 2 GB
# download over the server's Wi-Fi once hung its network until a power cycle.
BASE_TAG="personal-sparring-base:$(git show "$SHA:Dockerfile.base" | grep -Ev '^[[:space:]]*(#|$)'   | { if command -v sha256sum >/dev/null 2>&1; then sha256sum; else shasum -a 256; fi; } | cut -c1-12)"
BASE_STATE="$(ssh "$DEPLOY_HOST" "docker image inspect '$BASE_TAG' >/dev/null 2>&1 && echo present || echo missing")"
case "$BASE_STATE" in
  present) BUILD_BASE="" ;;
  missing)
    if [[ "${DEPLOY_BUILD_BASE:-}" != "1" ]]; then
      echo "!! base image ${BASE_TAG} is missing on the server. Building it downloads ~2 GB"         "(dependencies, Whisper model, Piper voice): rerun with DEPLOY_BUILD_BASE=1,"         "ideally over a wired connection. Nothing was changed on the server." >&2
      exit 4
    fi
    BUILD_BASE="DOCKER_BUILDKIT=0 docker build -f Dockerfile.base -t '$BASE_TAG' . && "
    ;;
  *)
    echo "!! could not check the base image on the server (got: '${BASE_STATE}')" >&2
    exit 1
    ;;
esac

# Replace the code but keep .env and docker-compose.override.yml on the server.
# Only wipe a directory that is new/empty or was created by a previous deploy (REVISION).
ssh "$DEPLOY_HOST" "mkdir -p '$DEPLOY_DIR' && cd '$DEPLOY_DIR' && \
  if [ -n \"\$(ls -A | grep -vxE '\\.env|docker-compose\\.override\\.yml')\" ] && [ ! -f REVISION ]; then \
    echo 'refusing to wipe a directory not created by deploy.sh' >&2; exit 3; fi && \
  find . -mindepth 1 -maxdepth 1 ! -name .env ! -name docker-compose.override.yml -exec rm -rf {} +"
git archive --format=tar "$SHA" | ssh "$DEPLOY_HOST" "tar -x -C '$DEPLOY_DIR'"
ssh "$DEPLOY_HOST" "cd '$DEPLOY_DIR' && echo '$SHA' > REVISION && test -f .env || { echo 'missing .env on server' >&2; exit 1; }"

# Classic builder on purpose: BuildKit does not reuse the classic layer cache, so `compose up
# --build` re-downloaded the models on every deploy. The app image only adds the code on top
# of the base, so a deploy downloads nothing unless the dependencies changed.
ssh "$DEPLOY_HOST" "cd '$DEPLOY_DIR' && ${BUILD_BASE}  DOCKER_BUILDKIT=0 docker build --build-arg BASE_IMAGE='$BASE_TAG' -t personal-sparring:local . &&   API_PORT='$API_PORT' docker compose up -d --no-build --remove-orphans"

echo "==> Waiting for health check"
ssh "$DEPLOY_HOST" "for i in \$(seq 1 30); do \
  curl -fsS http://127.0.0.1:${API_PORT}/health >/dev/null 2>&1 && echo healthy && exit 0; sleep 2; done; \
  docker logs --tail 50 personal-sparring-api >&2; exit 1"
echo "==> Deployed ${SHA:0:12}"

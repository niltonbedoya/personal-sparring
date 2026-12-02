# App image: the code on top of the base image (Python, dependencies and models), which
# Dockerfile.base builds. scripts/deploy.sh passes BASE_IMAGE=personal-sparring-base:<hash>.
# Local build: build Dockerfile.base as personal-sparring-base:local first.
ARG BASE_IMAGE=personal-sparring-base:local
FROM ${BASE_IMAGE}

# Dependency changes since the base was built install here as a small delta, before the
# code, so code-only deploys reuse this layer and download nothing.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src ./src
COPY scripts ./scripts
RUN uv sync --locked --no-dev

RUN useradd --uid 10001 --create-home sparring \
    && mkdir -p /app/data \
    && chown -R sparring /app/data
USER sparring

ENV PATH="/app/.venv/bin:$PATH" \
    DATABASE_URL=sqlite:////app/data/sparring_local.db \
    CHECKPOINT_DB_PATH=/app/data/checkpoints.db

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# Single worker on purpose: the embedded scheduler must run exactly once.
CMD ["uvicorn", "--factory", "personal_sparring.main:build", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "100"]

# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    LITELLM_LOCAL_MODEL_COST_MAP=True

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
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

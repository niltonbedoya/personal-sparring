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

# Bake the Whisper model into the image (before the code, so code changes reuse this layer):
# the runtime container is read-only and transcribes offline. `small` adds ~470 MB.
ARG WHISPER_MODEL=small
ENV WHISPER_MODEL=${WHISPER_MODEL} \
    WHISPER_MODEL_DIR=/opt/whisper-models
RUN /app/.venv/bin/python -c "import os; from faster_whisper.utils import download_model; name = os.environ['WHISPER_MODEL']; download_model(name, output_dir=os.path.join(os.environ['WHISPER_MODEL_DIR'], name))" \
    && rm -rf /root/.cache/huggingface \
    && chmod -R a+rX "$WHISPER_MODEL_DIR"
# Bake the Piper voice (spoken replies to voice notes, ~60 MB): `.onnx` + `.onnx.json`.
ARG PIPER_VOICE=es_ES-davefx-medium
ENV PIPER_VOICE=${PIPER_VOICE} \
    PIPER_VOICE_DIR=/opt/piper-voices
RUN mkdir -p "$PIPER_VOICE_DIR" \
    && /app/.venv/bin/python -m piper.download_voices --data-dir "$PIPER_VOICE_DIR" "$PIPER_VOICE" \
    && test -f "$PIPER_VOICE_DIR/$PIPER_VOICE.onnx" \
    && test -f "$PIPER_VOICE_DIR/$PIPER_VOICE.onnx.json" \
    && chmod -R a+rX "$PIPER_VOICE_DIR"
# Never reach the Hugging Face Hub at runtime.
ENV HF_HUB_OFFLINE=1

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

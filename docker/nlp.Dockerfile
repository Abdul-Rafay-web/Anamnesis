# Multi-stage hardened non-root Dockerfile for Anamnesis Sharded NLP Worker with pre-baked INT8 ONNX models
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    OMP_NUM_THREADS=1 \
    ORT_INTRA_OP_NUM_THREADS=2

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY scripts ./scripts
COPY eval ./eval

RUN uv sync --frozen --no-dev && \
    /app/.venv/bin/python -m scripts.export_onnx --output-dir /app/models

FROM python:3.12-slim-bookworm AS runtime

RUN groupadd --gid 10001 anamnesis && \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin anamnesis

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    ORT_INTRA_OP_NUM_THREADS=2 \
    ANAMNESIS_ONNX_MODEL_DIR="/app/models"

COPY --from=builder --chown=10001:10001 /app /app

USER 10001:10001

CMD ["python", "-m", "anamnesis.streaming.worker"]


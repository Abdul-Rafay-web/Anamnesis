# Multi-stage hardened non-root Dockerfile for Anamnesis stateless REST API & Workspace
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY web ./web
COPY scripts ./scripts
COPY eval ./eval
COPY alembic ./alembic

RUN uv sync --frozen --no-dev

FROM python:3.12-slim-bookworm AS runtime

RUN groupadd --gid 10001 anamnesis && \
    useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin anamnesis

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    ORT_INTRA_OP_NUM_THREADS=2

COPY --from=builder --chown=10001:10001 /app /app

USER 10001:10001
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=2s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=1)"]

CMD ["uvicorn", "anamnesis.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]


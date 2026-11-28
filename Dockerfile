# Root Dockerfile compatible with Hugging Face Spaces (Zero-Card Free 16GB RAM), Railway, & Render
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md alembic.ini ./
COPY src ./src
COPY web ./web
COPY scripts ./scripts
COPY eval ./eval
COPY alembic ./alembic

RUN uv sync --frozen --no-dev

FROM python:3.12-slim-bookworm AS runtime

# UID 1000 matches Hugging Face Spaces non-root container runtime cleanly
RUN groupadd --gid 1000 anamnesis && \
    useradd --uid 1000 --gid 1000 --create-home --shell /usr/sbin/nologin anamnesis

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    HOME="/home/anamnesis" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    ORT_INTRA_OP_NUM_THREADS=2

COPY --from=builder --chown=1000:1000 /app /app

USER 1000:1000
EXPOSE 7860 8000

CMD ["python", "-m", "scripts.prod_bootstrap"]

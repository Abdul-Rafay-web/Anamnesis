"""Zero-touch cloud container entrypoint (`python -m scripts.prod_bootstrap`).

When `ANAMNESIS_AUTO_BOOTSTRAP=true` is set in Railway / Render / Fly.io environment variables,
this script idempotently:
  1. Enables required PostgreSQL extensions (`vector`, `citext`, `pgcrypto`, `btree_gist`).
  2. Runs `alembic upgrade head`.
  3. Seeds public-domain ICD-10, clean CPT, payers, 768-D embeddings, and clinic roster.
Then replaces the current process (`os.execv`) with `uvicorn` bound to `0.0.0.0:${PORT:-8000}`.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys

from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from anamnesis.config import get_settings, normalize_cloud_pg_url
from scripts.build_embeddings import build_and_seed_embeddings
from scripts.load_cpt_labels import seed_cpt_and_defaults
from scripts.load_icd10 import seed_icd10_codes
from scripts.seed_clinic import seed_default_clinic


async def _enable_extensions() -> None:
    settings = get_settings()
    mig_url = str(normalize_cloud_pg_url(str(settings.db.migration_url)))
    mig_engine = create_async_engine(mig_url)
    try:
        async with mig_engine.begin() as conn:
            for ext in ("vector", "citext", "pgcrypto", "btree_gist"):
                await conn.execute(text(f"CREATE EXTENSION IF NOT EXISTS {ext}"))
    finally:
        await mig_engine.dispose()


async def _seed_catalog_and_clinic() -> None:
    settings = get_settings()
    job_url = str(normalize_cloud_pg_url(str(settings.db.job_url)))
    job_engine = create_async_engine(job_url)
    try:
        await seed_icd10_codes(job_engine)
        await seed_cpt_and_defaults(job_engine)
        await build_and_seed_embeddings(job_engine)
        await seed_default_clinic(job_engine)
    finally:
        await job_engine.dispose()


def main() -> None:
    if os.environ.get("ANAMNESIS_AUTO_BOOTSTRAP", "").strip().lower() in {"1", "true", "yes"}:
        print("[anamnesis] Running idempotent cloud database bootstrap...", flush=True)
        asyncio.run(_enable_extensions())
        subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], check=True)
        asyncio.run(_seed_catalog_and_clinic())
        print("[anamnesis] Cloud database bootstrap complete!", flush=True)

    default_port = "7860" if os.environ.get("SPACE_ID") else "8000"
    port = os.environ.get("PORT", default_port).strip() or default_port
    os.execv(  # noqa: S606
        sys.executable,
        [
            sys.executable,
            "-m",
            "uvicorn",
            "anamnesis.main:app",
            "--host",
            "0.0.0.0",  # noqa: S104
            "--port",
            port,
            "--no-access-log",
        ],
    )


if __name__ == "__main__":
    main()

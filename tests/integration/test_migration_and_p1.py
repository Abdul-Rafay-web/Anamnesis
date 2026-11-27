"""Live PostgreSQL + Redis integration tests for Phase 1 hardened schema & catalog.

Run when local containers are up:
    uv run pytest -m integration tests/integration/test_migration_and_p1.py
"""

from __future__ import annotations

import subprocess
import sys

import pytest
from scripts.load_cpt_labels import seed_cpt_and_defaults
from scripts.load_icd10 import seed_icd10_codes
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError

from anamnesis.config import get_settings
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.ids import new_id

pytestmark = pytest.mark.integration


def _run_alembic(*args: str) -> None:
    subprocess.run(  # noqa: S603
        [sys.executable, "-m", "alembic", *args],
        check=True,
        capture_output=True,
        text=True,
    )


async def test_migration_roundtrip_least_privilege_and_constraints() -> None:
    # 1. Verify clean upgrade -> downgrade -> upgrade cycle as anamnesis_owner
    _run_alembic("upgrade", "head")
    _run_alembic("downgrade", "base")
    _run_alembic("upgrade", "head")

    settings = get_settings()
    engine = create_oltp_engine(settings)  # Connects as anamnesis_app (NOSUPERUSER)
    try:
        # 2. Seed public-domain ICD-10-CM and clean CPT catalogs
        icd_count = await seed_icd10_codes(engine)
        cpt_counts = await seed_cpt_and_defaults(engine)
        assert icd_count >= 500
        assert cpt_counts["cpt_codes"] >= 30

        # 3. Verify anamnesis_app can INSERT into audit_log but is BLOCKED from DELETE/UPDATE
        async with engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO audit_log (action, entity_type, payload) "
                    "VALUES ('test.event', 'system', '{}'::jsonb)"
                )
            )

        with pytest.raises(DBAPIError):
            async with engine.begin() as conn:
                await conn.execute(text("DELETE FROM audit_log"))

        with pytest.raises(DBAPIError):
            async with engine.begin() as conn:
                await conn.execute(text("UPDATE audit_log SET action = 'tampered'"))

        # 4. Verify GIN tsvector lexical search returns M25.561 for 'right knee pain'
        async with engine.connect() as conn:
            res = await conn.execute(
                text(
                    "SELECT code FROM codes "
                    "WHERE code_system = 'icd10cm' "
                    "AND tsv @@ websearch_to_tsquery('english', 'right knee pain') "
                    "LIMIT 5"
                )
            )
            found = [row[0] for row in res.all()]
            assert "M25.561" in found

        # 5. Verify GiST non-overlap exclusion on timed service_segments
        user_id = new_id()
        patient_id = new_id()
        session_id = new_id()
        async with engine.begin() as conn:
            payer_id = (await conn.execute(text("SELECT id FROM payers LIMIT 1"))).scalar_one()
            code_set_id = (
                await conn.execute(text("SELECT id FROM code_sets LIMIT 1"))
            ).scalar_one()
            await conn.execute(
                text(
                    "INSERT INTO users (id, email, password_hash, role, discipline) "
                    "VALUES (:id, :email, 'hash', 'clinician', 'pt')"
                ),
                {"id": user_id, "email": f"gist-{user_id}@clinic.example"},
            )
            await conn.execute(
                text(
                    "INSERT INTO patients (id, external_ref, payer_id) "
                    "VALUES (:id, :ref, :payer_id)"
                ),
                {"id": patient_id, "ref": f"PAT-{patient_id}", "payer_id": payer_id},
            )
            await conn.execute(
                text(
                    "INSERT INTO sessions (id, patient_id, clinician_id, payer_id, "
                    "code_set_id, discipline, status, consent_at) "
                    "VALUES (:id, :pid, :cid, :payer, :cs, 'pt', 'live', now())"
                ),
                {
                    "id": session_id,
                    "pid": patient_id,
                    "cid": user_id,
                    "payer": payer_id,
                    "cs": code_set_id,
                },
            )
            await conn.execute(
                text(
                    "INSERT INTO service_segments "
                    "(id, session_id, cpt_code, is_timed, source, status, start_ms, end_ms) "
                    "VALUES (:id, :sid, '97110', true, 'manual', 'closed', 0, 900000)"
                ),
                {"id": new_id(), "sid": session_id},
            )

        # Overlapping [600000, 1200000) MUST be rejected by GiST exclusion constraint
        with pytest.raises(IntegrityError):
            async with engine.begin() as conn:
                await conn.execute(
                    text(
                        "INSERT INTO service_segments "
                        "(id, session_id, cpt_code, is_timed, source, status, start_ms, end_ms) "
                        "VALUES (:id, :sid, '97140', true, 'manual', 'closed', 600000, 1200000)"
                    ),
                    {"id": new_id(), "sid": session_id},
                )
    finally:
        await engine.dispose()

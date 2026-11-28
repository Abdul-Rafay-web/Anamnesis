"""Idempotent clinic account & sample patient seeder (`scripts/seed_clinic.py`).

Creates a ready-to-use outpatient clinic roster in PostgreSQL without copying any real PHI:
  - Clinician: `dr.sarah.chen@meridianrehab.org` / `Anamnesis2026!` (`PT`)
  - 3 opaque MRNs (`MRN-88412`, `MRN-88419`, `MRN-88425`) bound to Medicare & Commercial payers.

Usage:
    uv run python -m scripts.seed_clinic
"""

from __future__ import annotations

import asyncio

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncEngine

from anamnesis.config import get_settings
from anamnesis.db.models import PatientORM, PayerORM, UserORM
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.enums import Discipline, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.security.auth import PasswordService

DEFAULT_CLINICIAN_EMAIL = "dr.sarah.chen@meridianrehab.org"
DEFAULT_CLINICIAN_PASSWORD = "Anamnesis2026!"  # noqa: S105


async def seed_default_clinic(engine: AsyncEngine) -> dict[str, str]:
    pw_svc = PasswordService()
    async with engine.begin() as conn:
        medicare_id = (
            await conn.execute(select(PayerORM.id).where(PayerORM.name == "Medicare Part B"))
        ).scalar_one_or_none()
        commercial_id = (
            await conn.execute(
                select(PayerORM.id).where(PayerORM.name != "Medicare Part B").limit(1)
            )
        ).scalar_one_or_none()

        existing_user = (
            await conn.execute(select(UserORM.id).where(UserORM.email == DEFAULT_CLINICIAN_EMAIL))
        ).scalar_one_or_none()
        if existing_user is None:
            await conn.execute(
                insert(UserORM).values(
                    id=new_id(),
                    email=DEFAULT_CLINICIAN_EMAIL,
                    password_hash=pw_svc.hash_password(DEFAULT_CLINICIAN_PASSWORD),
                    role=UserRole.CLINICIAN,
                    discipline=Discipline.PT,
                    is_active=True,
                )
            )

        roster = [
            ("MRN-88412", medicare_id),
            ("MRN-88419", commercial_id or medicare_id),
            ("MRN-88425", medicare_id),
        ]
        for ref, payer_id in roster:
            exists = (
                await conn.execute(select(PatientORM.id).where(PatientORM.external_ref == ref))
            ).scalar_one_or_none()
            if exists is None:
                await conn.execute(
                    insert(PatientORM).values(
                        id=new_id(),
                        external_ref=ref,
                        payer_id=payer_id,
                    )
                )

    return {
        "clinician_email": DEFAULT_CLINICIAN_EMAIL,
        "clinician_password": DEFAULT_CLINICIAN_PASSWORD,
        "patients": "MRN-88412, MRN-88419, MRN-88425",
    }


async def _main() -> None:
    engine = create_oltp_engine(get_settings())
    try:
        info = await seed_default_clinic(engine)
        print("Seeded clinic credentials & patient roster:", info)
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())

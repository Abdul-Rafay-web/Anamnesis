"""Public-domain ICD-10-CM catalog parser and PostgreSQL seeder.

Reads ONLY the CMS/CDC public-domain ICD-10-CM section from
`docs/reference/medexa-fe-cpt-icd10-codes.txt` (never touching the copyrighted
AMA CPT lines above it) and supplements core outpatient PT/OT/SLP diagnoses.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine

from anamnesis.config import get_settings
from anamnesis.db.models import CodeORM
from anamnesis.db.session import create_job_engine
from anamnesis.domain.enums import CodeSystem
from anamnesis.domain.models import Code

_ICD10_CODE_RE = re.compile(r"^[A-TV-Z][0-9][0-9AB](?:\.[0-9A-TV-Z]{1,4})?$")
_DEFAULT_REFERENCE_FILE = (
    Path(__file__).resolve().parent.parent / "docs" / "reference" / "icd10cm_public_domain.txt"
)

# Public-domain CMS/CDC ICD-10-CM therapy diagnoses guaranteed to be present
CORE_THERAPY_ICD10: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("M25.561", "Pain in right knee", ("right knee ache", "right knee pain", "dahina ghutna dard")),
    ("M25.562", "Pain in left knee", ("left knee ache", "left knee pain", "baya ghutna dard")),
    ("M25.511", "Pain in right shoulder", ("right shoulder pain", "right shoulder ache")),
    ("M25.512", "Pain in left shoulder", ("left shoulder pain", "left shoulder ache")),
    ("M54.50", "Low back pain, unspecified", ("lumbar pain", "kamar dard", "lower back ache")),
    ("M54.2", "Cervicalgia", ("neck pain", "gardan dard")),
    (
        "M75.101",
        "Unspecified rotator cuff tear or rupture of right shoulder, not specified as traumatic",
        ("right rotator cuff tear",),
    ),
    (
        "M75.102",
        "Unspecified rotator cuff tear or rupture of left shoulder, not specified as traumatic",
        ("left rotator cuff tear",),
    ),
    ("M17.11", "Unilateral primary osteoarthritis, right knee", ("right knee arthritis",)),
    ("M17.12", "Unilateral primary osteoarthritis, left knee", ("left knee arthritis",)),
    ("M62.81", "Muscle weakness (generalized)", ("weakness", "kamzori", "deconditioning")),
    ("R26.89", "Other abnormalities of gait and mobility", ("gait instability", "limping")),
    ("R26.2", "Difficulty in walking, not elsewhere classified", ("trouble walking",)),
    ("R42", "Dizziness and giddiness", ("vertigo", "chakkar", "lightheadedness")),
    ("R13.10", "Dysphagia, unspecified", ("swallowing difficulty", "nigalnay mein mushkil")),
    ("R47.01", "Aphasia", ("word finding difficulty", "expressive language impairment")),
    ("R47.1", "Dysarthria and anarthria", ("slurred speech",)),
    ("G56.01", "Carpal tunnel syndrome, right upper limb", ("right wrist numbness",)),
    ("G56.02", "Carpal tunnel syndrome, left upper limb", ("left wrist numbness",)),
    (
        "S93.401A",
        "Sprain of unspecified ligament of right ankle, initial encounter",
        ("right ankle sprain",),
    ),
    (
        "S93.402A",
        "Sprain of unspecified ligament of left ankle, initial encounter",
        ("left ankle sprain",),
    ),
)


def derive_parent_code(icd_code: str) -> str | None:
    """Derive the 3-character ICD-10-CM category parent (e.g., M25.561 -> M25)."""
    if "." in icd_code:
        return icd_code.split(".", 1)[0]
    if len(icd_code) > 3:
        return icd_code[:3]
    return None


def parse_icd10_reference(path: Path = _DEFAULT_REFERENCE_FILE) -> list[Code]:
    """Parse strictly the ICD-10-CM section from the legacy reference export."""
    by_code: dict[str, Code] = {}

    if path.exists():
        in_icd10_section = path.name == "icd10cm_public_domain.txt"
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("ICD-10"):
                in_icd10_section = True
                continue
            if not in_icd10_section or line.startswith("==="):
                continue
            if "|" not in line:
                continue
            code_part, label_part = (part.strip() for part in line.split("|", 1))
            if not _ICD10_CODE_RE.match(code_part) or not label_part:
                continue
            by_code[code_part] = Code(
                code_system=CodeSystem.ICD10CM,
                code=code_part,
                label=label_part,
                inclusion=(),
                parent_code=derive_parent_code(code_part),
                is_billable=True,
                is_timed=False,
                unit_minutes=None,
            )

    for code_val, label, inclusions in CORE_THERAPY_ICD10:
        existing = by_code.get(code_val)
        merged_inclusions = tuple(
            dict.fromkeys([*(existing.inclusion if existing else ()), *inclusions])
        )
        by_code[code_val] = Code(
            code_system=CodeSystem.ICD10CM,
            code=code_val,
            label=existing.label if existing else label,
            inclusion=merged_inclusions,
            parent_code=derive_parent_code(code_val),
            is_billable=True,
            is_timed=False,
            unit_minutes=None,
        )

    return [by_code[k] for k in sorted(by_code)]


async def seed_icd10_codes(engine: AsyncEngine, codes: list[Code] | None = None) -> int:
    """Upsert public-domain ICD-10-CM codes into PostgreSQL."""
    items = codes if codes is not None else parse_icd10_reference()
    if not items:
        return 0

    rows = [
        {
            "code_system": item.code_system,
            "code": item.code,
            "label": item.label,
            "inclusion": list(item.inclusion),
            "parent_code": item.parent_code,
            "is_billable": item.is_billable,
            "is_timed": False,
            "unit_minutes": None,
        }
        for item in items
    ]
    stmt = pg_insert(CodeORM).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[CodeORM.code_system, CodeORM.code],
        set_={
            "label": stmt.excluded.label,
            "inclusion": stmt.excluded.inclusion,
            "parent_code": stmt.excluded.parent_code,
            "is_billable": stmt.excluded.is_billable,
        },
    )
    async with engine.begin() as conn:
        await conn.execute(stmt)
    return len(rows)


async def _main() -> None:
    settings = get_settings()
    engine = create_job_engine(settings)
    try:
        count = await seed_icd10_codes(engine)
        print(f"Seeded {count} public-domain ICD-10-CM codes.")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())

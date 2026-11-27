"""Copyright-clean outpatient PT/OT/SLP CPT catalog, starter payers, code sets, and keyterms.

MANDATORY COPYRIGHT RULE (docs/reference/COPYRIGHT_NOTICE.md):
  NEVER copy official AMA long CPT descriptors from `medexa-fe-cpt-icd10-codes.txt`.
  Every `label` below is 100% original, concise clinical phrasing authored for Anamnesis.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine

from anamnesis.config import get_settings
from anamnesis.db.models import (
    CodeORM,
    CodeSetMemberORM,
    CodeSetORM,
    KeytermSetORM,
    PayerORM,
)
from anamnesis.db.session import create_job_engine
from anamnesis.domain.enums import CodeSystem, MinutePolicy, TimedRule
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import Code


@dataclass(frozen=True, slots=True)
class CleanCptEntry:
    code: str
    label: str
    is_timed: bool
    unit_minutes: int | None
    inclusion: tuple[str, ...]
    disciplines: tuple[str, ...]


# 30 original outpatient PT/OT/SLP CPT clinical labels (zero AMA long prose)
CLEAN_THERAPY_CPT_CATALOG: tuple[CleanCptEntry, ...] = (
    # --- Physical Therapy Evaluations (Untimed) ---
    CleanCptEntry(
        "97161", "PT evaluation, low complexity", False, None, ("initial pt eval low",), ("pt",)
    ),
    CleanCptEntry(
        "97162",
        "PT evaluation, moderate complexity",
        False,
        None,
        ("initial pt eval moderate",),
        ("pt",),
    ),
    CleanCptEntry(
        "97163", "PT evaluation, high complexity", False, None, ("initial pt eval high",), ("pt",)
    ),
    CleanCptEntry(
        "97164", "PT re-evaluation", False, None, ("pt re-eval", "progress re-evaluation"), ("pt",)
    ),
    # --- Occupational Therapy Evaluations (Untimed) ---
    CleanCptEntry(
        "97165", "OT evaluation, low complexity", False, None, ("initial ot eval low",), ("ot",)
    ),
    CleanCptEntry(
        "97166",
        "OT evaluation, moderate complexity",
        False,
        None,
        ("initial ot eval moderate",),
        ("ot",),
    ),
    CleanCptEntry(
        "97167", "OT evaluation, high complexity", False, None, ("initial ot eval high",), ("ot",)
    ),
    CleanCptEntry("97168", "OT re-evaluation", False, None, ("ot re-eval",), ("ot",)),
    # --- Core Timed 15-Minute Therapy Procedures ---
    CleanCptEntry(
        "97110",
        "Therapeutic exercise, 15 min",
        True,
        15,
        ("strength training", "rom exercises", "stretching", "warjish"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97112",
        "Neuromuscular re-education, 15 min",
        True,
        15,
        ("balance training", "proprioception", "posture control"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97113",
        "Aquatic therapy exercises, 15 min",
        True,
        15,
        ("pool therapy", "hydrotherapy"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97116",
        "Gait training therapy, 15 min",
        True,
        15,
        ("walking mechanics", "stair training", "walker training"),
        ("pt",),
    ),
    CleanCptEntry(
        "97140",
        "Manual therapy techniques, 15 min",
        True,
        15,
        ("joint mobilization", "soft tissue release", "myofascial"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97530",
        "Functional therapeutic activities, 15 min",
        True,
        15,
        ("sit to stand", "lifting mechanics", "reaching drills"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97535",
        "Self-care and home management training, 15 min",
        True,
        15,
        ("adl training", "dressing", "kitchen safety"),
        ("ot", "pt"),
    ),
    CleanCptEntry(
        "97537",
        "Community and work reintegration training, 15 min",
        True,
        15,
        ("ergonomic coaching", "return to work"),
        ("ot", "pt"),
    ),
    CleanCptEntry(
        "97542",
        "Wheelchair management training, 15 min",
        True,
        15,
        ("wheelchair propulsion", "seating assessment"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97750",
        "Physical performance test or measurement, 15 min",
        True,
        15,
        ("functional capacity test", "grip strength test"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97760",
        "Orthotic fitting and training, 15 min",
        True,
        15,
        ("brace fitting", "splint training"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97761",
        "Prosthetic training, 15 min",
        True,
        15,
        ("prosthesis gait", "limb fitting"),
        ("pt", "ot"),
    ),
    # --- Modalities (Timed vs Untimed) ---
    CleanCptEntry(
        "97010",
        "Hot or cold pack application",
        False,
        None,
        ("ice pack", "heat pack", "moist heat"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97012",
        "Mechanical traction therapy",
        False,
        None,
        ("cervical traction", "lumbar traction"),
        ("pt",),
    ),
    CleanCptEntry(
        "97014",
        "Unattended electrical stimulation",
        False,
        None,
        ("e-stim unattended", "tens"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97032",
        "Attended electrical stimulation, 15 min",
        True,
        15,
        ("manual e-stim", "nmes attended"),
        ("pt", "ot"),
    ),
    CleanCptEntry(
        "97035", "Therapeutic ultrasound, 15 min", True, 15, ("ultrasound modality",), ("pt", "ot")
    ),
    CleanCptEntry(
        "97150",
        "Group therapeutic procedures",
        False,
        None,
        ("group exercise class",),
        ("pt", "ot"),
    ),
    # --- Speech-Language Pathology (Untimed & Timed) ---
    CleanCptEntry(
        "92521", "Speech fluency evaluation", False, None, ("stuttering eval",), ("slp",)
    ),
    CleanCptEntry(
        "92522", "Speech sound production evaluation", False, None, ("articulation eval",), ("slp",)
    ),
    CleanCptEntry(
        "92523",
        "Speech and language comprehension evaluation",
        False,
        None,
        ("aphasia eval", "language assessment"),
        ("slp",),
    ),
    CleanCptEntry(
        "92507",
        "Individual speech and language therapy",
        False,
        None,
        ("speech therapy session", "articulation drill"),
        ("slp",),
    ),
    CleanCptEntry(
        "92610",
        "Oral and pharyngeal swallowing evaluation",
        False,
        None,
        ("dysphagia eval", "swallow screen"),
        ("slp",),
    ),
    CleanCptEntry(
        "92526",
        "Swallowing and oral function therapy",
        False,
        None,
        ("dysphagia treatment", "swallowing exercises"),
        ("slp",),
    ),
)

STARTER_PAYERS: tuple[tuple[str, TimedRule, MinutePolicy], ...] = (
    ("Medicare Part B", TimedRule.CMS_8_MINUTE, MinutePolicy.FLOOR_WHOLE_MINUTES),
    ("Commercial PPO Standard", TimedRule.AMA_MIDPOINT, MinutePolicy.FLOOR_WHOLE_MINUTES),
)

# Starter Deepgram keyterms (<= 100 terms per set) including bilingual English + Roman-Urdu cues
STARTER_KEYTERMS: dict[str, tuple[str, ...]] = {
    "outpatient_pt_default": (
        "therex",
        "therapeutic exercise",
        "manual therapy",
        "gait training",
        "neuromuscular re-education",
        "quad sets",
        "hamstring",
        "rotator cuff",
        "meniscus",
        "lumbar",
        "cervical",
        "patellofemoral",
        "dard",
        "sujan",
        "chakkar",
        "kamar",
        "ghutna",
    ),
    "outpatient_ot_default": (
        "ADL training",
        "self-care",
        "carpal tunnel",
        "fine motor",
        "splint",
        "ergonomic",
        "range of motion",
        "dard",
        "sujan",
    ),
    "outpatient_slp_default": (
        "dysphagia",
        "aphasia",
        "dysarthria",
        "articulation",
        "swallowing",
        "fluency",
        "aspiration",
    ),
}


def build_clean_cpt_codes() -> list[Code]:
    """Return domain Code records for all copyright-clean outpatient therapy CPTs."""
    return [
        Code(
            code_system=CodeSystem.CPT,
            code=entry.code,
            label=entry.label,
            inclusion=entry.inclusion,
            parent_code=None,
            is_billable=True,
            is_timed=entry.is_timed,
            unit_minutes=entry.unit_minutes,
        )
        for entry in CLEAN_THERAPY_CPT_CATALOG
    ]


async def seed_cpt_and_defaults(engine: AsyncEngine) -> dict[str, int]:
    """Upsert clean CPT codes, starter payers, discipline code sets, and keyterms."""
    cpt_rows = [
        {
            "code_system": CodeSystem.CPT,
            "code": e.code,
            "label": e.label,
            "inclusion": list(e.inclusion),
            "parent_code": None,
            "is_billable": True,
            "is_timed": e.is_timed,
            "unit_minutes": e.unit_minutes,
        }
        for e in CLEAN_THERAPY_CPT_CATALOG
    ]

    async with engine.begin() as conn:
        code_stmt = pg_insert(CodeORM).values(cpt_rows)
        code_stmt = code_stmt.on_conflict_do_update(
            index_elements=[CodeORM.code_system, CodeORM.code],
            set_={
                "label": code_stmt.excluded.label,
                "inclusion": code_stmt.excluded.inclusion,
                "is_timed": code_stmt.excluded.is_timed,
                "unit_minutes": code_stmt.excluded.unit_minutes,
            },
        )
        await conn.execute(code_stmt)

        # Upsert starter payers
        for name, rule, policy in STARTER_PAYERS:
            payer_stmt = (
                pg_insert(PayerORM)
                .values(
                    id=new_id(),
                    name=name,
                    timed_rule=rule,
                    minute_policy=policy.value,
                )
                .on_conflict_do_nothing(index_elements=[PayerORM.name])
            )
            await conn.execute(payer_stmt)

        # Upsert starter discipline code sets & memberships
        discipline_to_set = {
            "pt": "outpatient_pt_default",
            "ot": "outpatient_ot_default",
            "slp": "outpatient_slp_default",
        }
        set_ids: dict[str, object] = {}
        for disc, set_name in discipline_to_set.items():
            await conn.execute(
                pg_insert(CodeSetORM)
                .values(id=new_id(), name=set_name)
                .on_conflict_do_nothing(index_elements=[CodeSetORM.name])
            )
            res = await conn.execute(select(CodeSetORM.id).where(CodeSetORM.name == set_name))
            code_set_id = res.scalar_one()
            set_ids[disc] = code_set_id

            member_rows = [
                {
                    "code_set_id": code_set_id,
                    "code_system": CodeSystem.CPT,
                    "code": e.code,
                }
                for e in CLEAN_THERAPY_CPT_CATALOG
                if disc in e.disciplines
            ]
            if member_rows:
                await conn.execute(
                    pg_insert(CodeSetMemberORM)
                    .values(member_rows)
                    .on_conflict_do_nothing(
                        index_elements=[
                            CodeSetMemberORM.code_set_id,
                            CodeSetMemberORM.code_system,
                            CodeSetMemberORM.code,
                        ]
                    )
                )

            existing_kt = await conn.execute(
                select(KeytermSetORM.id).where(KeytermSetORM.code_set_id == code_set_id)
            )
            if existing_kt.scalar_one_or_none() is None:
                await conn.execute(
                    pg_insert(KeytermSetORM).values(
                        id=new_id(),
                        code_set_id=code_set_id,
                        terms=list(STARTER_KEYTERMS[set_name]),
                    )
                )

    return {
        "cpt_codes": len(cpt_rows),
        "payers": len(STARTER_PAYERS),
        "code_sets": len(discipline_to_set),
    }


async def _main() -> None:
    settings = get_settings()
    engine = create_job_engine(settings)
    try:
        counts = await seed_cpt_and_defaults(engine)
        print(f"Seeded clean CPT catalog & defaults: {counts}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())

"""Seed 768-D `code_embeddings`, ICD-10 `code_set_members`, and UMLS/SNOMED->ICD-10 maps.

CLI usage:
    uv run python -m scripts.build_embeddings
"""

from __future__ import annotations

import asyncio

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine

from anamnesis.config import get_settings
from anamnesis.db.models import (
    CodeEmbeddingORM,
    CodeORM,
    CodeSetMemberORM,
    CodeSetORM,
    CuiSnomedORM,
    SnomedIcdMapORM,
)
from anamnesis.db.session import create_job_engine
from anamnesis.domain.enums import CodeSystem
from anamnesis.nlp.link import BiEncoderBackend, DeterministicClinicalBiEncoder

# Public-domain UMLS CUI -> SNOMED CT -> ICD-10-CM starter crosswalks
STARTER_CUI_SNOMED: tuple[tuple[str, int], ...] = (
    ("C2242796", 287045000),  # Pain in right knee
    ("C2242795", 287046004),  # Pain in left knee
    ("C0231749", 30989003),  # Knee pain unspecified
    ("C2032516", 287041009),  # Pain in right shoulder
    ("C2032515", 287042002),  # Pain in left shoulder
    ("C0024031", 279039007),  # Low back pain
    ("C0007859", 81680005),  # Cervicalgia / neck pain
    ("C0012833", 404640003),  # Dizziness and giddiness
    ("C0011168", 40739000),  # Dysphagia
    ("C0003537", 87486003),  # Aphasia
    ("C0013362", 8011004),  # Dysarthria
    ("C0004093", 26544005),  # Muscle weakness
    ("C0575081", 22325002),  # Gait abnormality
    ("C0007286", 57406009),  # Carpal tunnel syndrome
    ("C2048850", 44465007),  # Right ankle sprain
    ("C2048851", 44465008),  # Left ankle sprain
)

STARTER_SNOMED_ICD_MAP: tuple[tuple[int, int, int, str, str], ...] = (
    (287045000, 1, 1, "M25.561", "TRUE"),
    (287046004, 1, 1, "M25.562", "TRUE"),
    (30989003, 1, 1, "M25.561", "IFA right"),
    (30989003, 1, 2, "M25.562", "IFA left"),
    (287041009, 1, 1, "M25.511", "TRUE"),
    (287042002, 1, 1, "M25.512", "TRUE"),
    (279039007, 1, 1, "M54.50", "TRUE"),
    (81680005, 1, 1, "M54.2", "TRUE"),
    (404640003, 1, 1, "R42", "TRUE"),
    (40739000, 1, 1, "R13.10", "TRUE"),
    (87486003, 1, 1, "R47.01", "TRUE"),
    (8011004, 1, 1, "R47.1", "TRUE"),
    (26544005, 1, 1, "M62.81", "TRUE"),
    (22325002, 1, 1, "R26.89", "TRUE"),
    (57406009, 1, 1, "G56.01", "IFA right"),
    (57406009, 1, 2, "G56.02", "IFA left"),
    (44465007, 1, 1, "S93.401A", "TRUE"),
    (44465008, 1, 1, "S93.402A", "TRUE"),
)


async def build_and_seed_embeddings(
    engine: AsyncEngine,
    *,
    encoder: BiEncoderBackend | None = None,
    batch_size: int = 128,
) -> dict[str, int]:
    """Compute 768-D embeddings for all `codes`, populate maps, and link ICD-10 to code sets."""
    active_encoder = encoder or DeterministicClinicalBiEncoder()

    async with engine.begin() as conn:
        rows = (
            await conn.execute(
                select(CodeORM.code_system, CodeORM.code, CodeORM.label, CodeORM.inclusion)
            )
        ).all()

        total_embedded = 0
        for offset in range(0, len(rows), batch_size):
            chunk = rows[offset : offset + batch_size]
            texts = [f"{r[1]} {r[2]} {' '.join(r[3] or [])}".strip() for r in chunk]
            vectors = active_encoder.encode_batch(texts)
            emb_payload = [
                {
                    "code_system": r[0],
                    "code": r[1],
                    "model_name": active_encoder.model_name,
                    "embedding": vec,
                }
                for r, vec in zip(chunk, vectors, strict=True)
            ]
            stmt = pg_insert(CodeEmbeddingORM).values(emb_payload)
            stmt = stmt.on_conflict_do_update(
                index_elements=[
                    CodeEmbeddingORM.code_system,
                    CodeEmbeddingORM.code,
                    CodeEmbeddingORM.model_name,
                ],
                set_={"embedding": stmt.excluded.embedding},
            )
            await conn.execute(stmt)
            total_embedded += len(emb_payload)

        # Ensure all starter discipline code_sets also include all billable ICD-10-CM codes
        icd_codes = [r[1] for r in rows if r[0] == CodeSystem.ICD10CM]
        code_set_ids = (await conn.execute(select(CodeSetORM.id))).scalars().all()
        for cs_id in code_set_ids:
            for off in range(0, len(icd_codes), 250):
                member_batch = [
                    {
                        "code_set_id": cs_id,
                        "code_system": CodeSystem.ICD10CM,
                        "code": icd_code,
                    }
                    for icd_code in icd_codes[off : off + 250]
                ]
                if member_batch:
                    await conn.execute(
                        pg_insert(CodeSetMemberORM)
                        .values(member_batch)
                        .on_conflict_do_nothing(
                            index_elements=[
                                CodeSetMemberORM.code_set_id,
                                CodeSetMemberORM.code_system,
                                CodeSetMemberORM.code,
                            ]
                        )
                    )

        # Seed CUI -> SNOMED and SNOMED -> ICD-10 crosswalk tables
        cui_rows = [{"cui": cui, "snomed_id": snomed} for cui, snomed in STARTER_CUI_SNOMED]
        await conn.execute(
            pg_insert(CuiSnomedORM)
            .values(cui_rows)
            .on_conflict_do_nothing(index_elements=[CuiSnomedORM.cui, CuiSnomedORM.snomed_id])
        )

        map_rows = [
            {
                "snomed_id": snomed,
                "map_group": grp,
                "map_priority": prio,
                "icd_code": icd,
                "map_rule": rule,
            }
            for snomed, grp, prio, icd, rule in STARTER_SNOMED_ICD_MAP
        ]
        await conn.execute(
            pg_insert(SnomedIcdMapORM)
            .values(map_rows)
            .on_conflict_do_nothing(
                index_elements=[
                    SnomedIcdMapORM.snomed_id,
                    SnomedIcdMapORM.map_group,
                    SnomedIcdMapORM.map_priority,
                ]
            )
        )

    return {"embedded_codes": total_embedded, "cui_maps": len(STARTER_CUI_SNOMED)}


async def _main() -> None:
    settings = get_settings()
    engine = create_job_engine(settings)
    try:
        counts = await build_and_seed_embeddings(engine)
        print(f"Built & seeded embeddings + UMLS/SNOMED maps: {counts}")
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())

"""Live PostgreSQL + Redis Phase 4 integration test: HMAC redaction + `entities` DB rows."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.config import get_settings
from anamnesis.db.models import (
    CodeSetORM,
    EntityORM,
    PatientORM,
    PayerORM,
    SegmentORM,
    SessionORM,
    UserORM,
)
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.enums import CtxStatus, Discipline, SessionStatus, SpeakerRole, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.gateway.outbox import SessionOutbox
from anamnesis.nlp.pipeline import FastClinicalNlpProcessor, SqlEntityPersistence
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.security.crypto import EnvelopeCipher, generate_dek
from anamnesis.streaming.consumer import ShardConsumer, SqlSegmentHydrator
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.lease import ShardLeaseManager
from anamnesis.streaming.session_state import FencedSessionStateStore
from anamnesis.streaming.shards import publish_segment_to_shard, shard_for_session

pytestmark = pytest.mark.integration


async def test_live_phase4_worker_redacts_phi_in_redis_and_persists_entities_in_postgres() -> None:
    settings = get_settings()
    redis: Any = create_redis_client(settings)
    engine = create_oltp_engine(settings)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    executor = InferenceExecutor(max_workers=2)
    cipher = EnvelopeCipher.from_base64(settings.security.master_kek_b64.get_secret_value())

    clinician_id = new_id()
    patient_id = new_id()
    session_id = new_id()
    seg1_id = new_id()
    seg2_id = new_id()
    shard = shard_for_session(session_id, settings.redis.shard_count)
    raw_dek = generate_dek()

    try:
        async with engine.begin() as conn:
            payer_id = (await conn.execute(select(PayerORM.id).limit(1))).scalar_one()
            code_set_id = (await conn.execute(select(CodeSetORM.id).limit(1))).scalar_one()
            await conn.execute(
                insert(UserORM).values(
                    id=clinician_id,
                    email=f"p4-{clinician_id}@clinic.example",
                    password_hash="unused",
                    role=UserRole.CLINICIAN,
                    discipline=Discipline.PT,
                    is_active=True,
                )
            )
            await conn.execute(
                insert(PatientORM).values(
                    id=patient_id,
                    external_ref=f"P4-PAT-{patient_id}",
                    payer_id=payer_id,
                )
            )
            await conn.execute(
                insert(SessionORM).values(
                    id=session_id,
                    patient_id=patient_id,
                    clinician_id=clinician_id,
                    payer_id=payer_id,
                    code_set_id=code_set_id,
                    discipline=Discipline.PT,
                    status=SessionStatus.LIVE,
                    consent_at=datetime.now(UTC),
                    started_at=datetime.now(UTC),
                    dek_wrapped=cipher.wrap_dek(raw_dek, session_id=session_id),
                )
            )
            t1_raw = "Hello Ahmad, any numbness in your leg?"
            t2_raw = "Mr. Ahmad says: Nahi, bas right ghutna mein dard hai."
            for seq_num, seg_id, spk, role, txt in (
                (1, seg1_id, 0, SpeakerRole.CLINICIAN, t1_raw),
                (2, seg2_id, 1, SpeakerRole.PATIENT, t2_raw),
            ):
                await conn.execute(
                    insert(SegmentORM).values(
                        id=seg_id,
                        session_id=session_id,
                        seq=seq_num,
                        speaker=spk,
                        role=role,
                        start_ms=seq_num * 1000,
                        end_ms=seq_num * 1000 + 800,
                        text_enc=cipher.encrypt_segment_text(
                            txt, dek=raw_dek, session_id=session_id, segment_id=seg_id
                        ),
                        text_redacted=txt,
                        asr_conf=0.96,
                    )
                )

        await redis.delete(f"anamnesis:lease:{shard}")
        lease_mgr = ShardLeaseManager(redis, worker_id="p4-live-worker", ttl_ms=5_000)
        lease = await lease_mgr.try_acquire(shard)
        assert lease is not None

        processor = FastClinicalNlpProcessor(
            executor,
            redactor=SessionPhiRedactor(redis=redis),
            persistence=SqlEntityPersistence(session_factory, cipher),
        )
        consumer = ShardConsumer(
            redis=redis,
            state_store=FencedSessionStateStore(redis, shard_count=settings.redis.shard_count),
            outbox=SessionOutbox(redis, shard_count=settings.redis.shard_count),
            hydrator=SqlSegmentHydrator(session_factory),
            processor=processor,
            block_ms=50,
        )
        await consumer.ensure_group(shard)

        # Drain any prior leftover messages on this shard before publishing our two segments
        await consumer.reclaim_pending(lease)
        while await consumer.poll_once(lease) > 0:
            pass

        await publish_segment_to_shard(
            redis,
            session_id=session_id,
            seq=1,
            segment_id=seg1_id,
            shard_count=settings.redis.shard_count,
        )
        await publish_segment_to_shard(
            redis,
            session_id=session_id,
            seq=2,
            segment_id=seg2_id,
            shard_count=settings.redis.shard_count,
        )

        processed = await consumer.poll_once(lease)
        assert processed == 2
        await lease_mgr.release(lease)

        # 1. Verify Redis redaction hash contains ONLY HMAC hex digests -> <PERSON_1>, zero "Ahmad"!
        raw_redact_hash = await redis.hgetall(f"anamnesis:redact:{session_id}")
        assert len(raw_redact_hash) == 1
        assert "ahmad" not in str(raw_redact_hash).lower()

        # 2. Verify PostgreSQL segments have consistent <PERSON_1> and EntityORM rows match!
        async with engine.connect() as conn:
            redacted_texts = (
                (
                    await conn.execute(
                        select(SegmentORM.text_redacted)
                        .where(SegmentORM.session_id == session_id)
                        .order_by(SegmentORM.seq.asc())
                    )
                )
                .scalars()
                .all()
            )
            assert redacted_texts == [
                "Hello <PERSON_1>, any numbness in your leg?",
                "Mr. <PERSON_1> says: Nahi, bas right ghutna mein dard hai.",
            ]

            ent_rows = (
                await conn.execute(
                    select(EntityORM.span_text, EntityORM.ctx_status, EntityORM.eligible).where(
                        EntityORM.session_id == session_id
                    )
                )
            ).all()
            by_span = {str(r[0]).lower(): (r[1], bool(r[2])) for r in ent_rows}
            assert by_span["dard"] == (CtxStatus.AFFIRMED, True)
    finally:
        executor.shutdown(wait=True)
        await redis.aclose()
        await engine.dispose()

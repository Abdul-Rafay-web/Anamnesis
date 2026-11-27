"""Live PostgreSQL (`pgvector >= 0.8.0`) + Redis Phase 5 end-to-end card lifecycle test."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from scripts.build_embeddings import build_and_seed_embeddings
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.config import EmitSettings, get_settings
from anamnesis.db.models import (
    CodeSetORM,
    PatientORM,
    PayerORM,
    SegmentORM,
    SessionORM,
    SuggestionORM,
    UserORM,
)
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.enums import CardStatus, Discipline, SessionStatus, SpeakerRole, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import User
from anamnesis.gateway.outbox import SessionOutbox
from anamnesis.main import create_app
from anamnesis.nlp.link import ConceptLinker, TwoTierEmbeddingCache
from anamnesis.nlp.pipeline import FastClinicalNlpProcessor, SqlEntityPersistence
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.nlp.retrieve import PostgresHybridRetriever
from anamnesis.security.crypto import EnvelopeCipher, generate_dek
from anamnesis.streaming.consumer import ShardConsumer, SqlSegmentHydrator
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.lease import ShardLeaseManager
from anamnesis.streaming.session_state import FencedSessionStateStore
from anamnesis.streaming.shards import publish_segment_to_shard, shard_for_session

pytestmark = pytest.mark.integration


async def test_live_pgvector_hybrid_rrf_card_emission_and_clinician_accept_tap() -> None:
    """Prove spoken 'my right knee aches going down stairs' (0 trigger words!) -> M25.561 card."""
    settings = get_settings()
    engine = create_oltp_engine(settings)
    redis: Any = create_redis_client(settings)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    executor = InferenceExecutor(max_workers=2)
    cipher = EnvelopeCipher.from_base64(settings.security.master_kek_b64.get_secret_value())

    clinician_id = new_id()
    patient_id = new_id()
    session_id = new_id()
    seg_id = new_id()
    shard = shard_for_session(session_id, settings.redis.shard_count)
    raw_dek = generate_dek()

    try:
        # 1. Seed 768-D pgvector embeddings + UMLS/SNOMED -> ICD-10 maps
        seeded = await build_and_seed_embeddings(engine)
        assert seeded["embedded_codes"] >= 500

        async with engine.begin() as conn:
            payer_id = (await conn.execute(select(PayerORM.id).limit(1))).scalar_one()
            code_set_id = (
                await conn.execute(
                    select(CodeSetORM.id).where(CodeSetORM.name == "outpatient_pt_default")
                )
            ).scalar_one()

            await conn.execute(
                insert(UserORM).values(
                    id=clinician_id,
                    email=f"p5-{clinician_id}@clinic.example",
                    password_hash="unused",
                    role=UserRole.CLINICIAN,
                    discipline=Discipline.PT,
                    is_active=True,
                )
            )
            await conn.execute(
                insert(PatientORM).values(
                    id=patient_id,
                    external_ref=f"P5-PAT-{patient_id}",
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
            spoken = "My right knee aches going down stairs."
            await conn.execute(
                insert(SegmentORM).values(
                    id=seg_id,
                    session_id=session_id,
                    seq=1,
                    speaker=1,
                    role=SpeakerRole.PATIENT,
                    start_ms=0,
                    end_ms=1800,
                    text_enc=cipher.encrypt_segment_text(
                        spoken, dek=raw_dek, session_id=session_id, segment_id=seg_id
                    ),
                    text_redacted=spoken,
                    asr_conf=0.97,
                )
            )

        await redis.delete(f"anamnesis:lease:{shard}")
        lease_mgr = ShardLeaseManager(redis, worker_id="p5-live-worker", ttl_ms=5_000)
        lease = await lease_mgr.try_acquire(shard)
        assert lease is not None

        processor = FastClinicalNlpProcessor(
            executor,
            redactor=SessionPhiRedactor(redis=redis),
            persistence=SqlEntityPersistence(session_factory, cipher),
            linker=ConceptLinker(cache=TwoTierEmbeddingCache(redis=redis)),
            retriever=PostgresHybridRetriever(session_factory),
            emit_settings=EmitSettings(stability_hold_ms=10),
        )
        outbox = SessionOutbox(redis, shard_count=settings.redis.shard_count)
        consumer = ShardConsumer(
            redis=redis,
            state_store=FencedSessionStateStore(redis, shard_count=settings.redis.shard_count),
            outbox=outbox,
            hydrator=SqlSegmentHydrator(session_factory),
            processor=processor,
            block_ms=20,
        )
        await consumer.ensure_group(shard)
        await consumer.reclaim_pending(lease)
        while await consumer.poll_once(lease) > 0:
            pass

        # 2. Publish spoken complaint -> worker runs 1-CTE pgvector HNSW RRF + 800ms heap
        await publish_segment_to_shard(
            redis,
            session_id=session_id,
            seq=1,
            segment_id=seg_id,
            shard_count=settings.redis.shard_count,
        )
        assert await consumer.poll_once(lease) == 1

        # Advance past stability hold window and drain matured card!
        import time

        await consumer.drain_stability_timers(
            lease,
            now_ms=(time.monotonic_ns() // 1_000_000) + 1_000,
        )
        await lease_mgr.release(lease)

        # 3. Verify `M25.561` card persisted in PostgreSQL `suggestions` AND Outbox!
        outbox_events = await outbox.replay_since(session_id, last_seen_seq=0)
        card_events = [e for e in outbox_events if e["type"] == "card.propose"]
        assert len(card_events) == 1
        assert card_events[0]["code"] == "M25.561"
        suggestion_id_str = str(card_events[0]["suggestion_id"])

        # 4. Clinician taps Accept + Primary Diagnosis via REST suggestions endpoint
        app = create_app(
            settings=settings,
            oltp_engine=engine,
            job_engine=engine,
            redis_client=redis,
        )
        async with app.router.lifespan_context(app):
            user_obj = User(
                id=clinician_id,
                email=f"p5-{clinician_id}@clinic.example",
                password_hash="unused",
                role=UserRole.CLINICIAN,
                discipline=Discipline.PT,
                is_active=True,
                created_at=datetime.now(UTC),
            )
            jwt_tok, _ = app.state.token_service.create_access_token(user_obj)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                decide_res = await client.post(
                    f"/v1/sessions/{session_id}/suggestions/{suggestion_id_str}/decide",
                    json={"decision": "accept", "is_primary": True, "at_ms": 2400},
                    headers={"Authorization": f"Bearer {jwt_tok}"},
                )
                assert decide_res.status_code == 200
                body = decide_res.json()
                assert body["code"] == "M25.561"
                assert body["status"] == CardStatus.ACCEPTED.value
                assert body["is_primary"] is True

        async with engine.connect() as conn:
            db_card = (
                await conn.execute(
                    select(
                        SuggestionORM.code, SuggestionORM.status, SuggestionORM.is_primary
                    ).where(SuggestionORM.session_id == session_id)
                )
            ).one()
            assert db_card[0] == "M25.561"
            assert db_card[1] == CardStatus.ACCEPTED
            assert db_card[2] is True
    finally:
        executor.shutdown(wait=True)
        await redis.aclose()
        await engine.dispose()

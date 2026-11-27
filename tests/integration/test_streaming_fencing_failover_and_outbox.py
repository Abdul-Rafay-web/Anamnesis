"""Live Redis + PostgreSQL Phase 3 integration test: Lua fencing, failover, and Outbox WS."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.config import get_settings
from anamnesis.db.models import (
    CodeSetORM,
    PatientORM,
    PayerORM,
    SegmentORM,
    SessionORM,
    UserORM,
)
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.enums import Discipline, SessionStatus, SpeakerRole, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import User
from anamnesis.gateway.outbox import SessionOutbox
from anamnesis.main import create_app
from anamnesis.security.crypto import EnvelopeCipher, generate_dek
from anamnesis.streaming.consumer import (
    Phase3PassthroughProcessor,
    ShardConsumer,
    SqlSegmentHydrator,
)
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.lease import FencingTokenRejectedError, ShardLeaseManager
from anamnesis.streaming.session_state import FencedSessionStateStore
from anamnesis.streaming.shards import publish_segment_to_shard, shard_for_session

pytestmark = pytest.mark.integration


async def test_live_redis_lua_fencing_xautoclaim_failover_and_ws_outbox_resume() -> None:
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
        # 1. Seed live Postgres session + 2 encrypted segments
        async with engine.begin() as conn:
            payer_id = (await conn.execute(select(PayerORM.id).limit(1))).scalar_one()
            code_set_id = (await conn.execute(select(CodeSetORM.id).limit(1))).scalar_one()
            await conn.execute(
                insert(UserORM).values(
                    id=clinician_id,
                    email=f"p3-{clinician_id}@clinic.example",
                    password_hash="unused",
                    role=UserRole.CLINICIAN,
                    discipline=Discipline.PT,
                    is_active=True,
                )
            )
            await conn.execute(
                insert(PatientORM).values(
                    id=patient_id,
                    external_ref=f"P3-PAT-{patient_id}",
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
            for seq_num, seg_id, txt in (
                (1, seg1_id, "Any numbness in your knee?"),
                (2, seg2_id, "Nahi, bas right ghutna dard."),
            ):
                await conn.execute(
                    insert(SegmentORM).values(
                        id=seg_id,
                        session_id=session_id,
                        seq=seq_num,
                        speaker=seq_num - 1,
                        role=SpeakerRole.CLINICIAN if seq_num == 1 else SpeakerRole.PATIENT,
                        start_ms=seq_num * 100,
                        end_ms=seq_num * 100 + 80,
                        text_enc=cipher.encrypt_segment_text(
                            txt, dek=raw_dek, session_id=session_id, segment_id=seg_id
                        ),
                        text_redacted=txt,
                        asr_conf=0.95,
                    )
                )

        # Clean shard lease key before test
        await redis.delete(f"anamnesis:lease:{shard}")

        # 2. Worker A acquires real Redis Lua lease (200ms TTL for fast failover test)
        worker_a = ShardLeaseManager(redis, worker_id="live-worker-A", ttl_ms=200)
        worker_b = ShardLeaseManager(redis, worker_id="live-worker-B", ttl_ms=200)
        state_store = FencedSessionStateStore(redis, shard_count=settings.redis.shard_count)
        outbox = SessionOutbox(redis, shard_count=settings.redis.shard_count)
        consumer = ShardConsumer(
            redis=redis,
            state_store=state_store,
            outbox=outbox,
            hydrator=SqlSegmentHydrator(session_factory),
            processor=Phase3PassthroughProcessor(executor),
            block_ms=50,
            min_claim_idle_ms=100,
        )

        lease_a = await worker_a.try_acquire(shard)
        assert lease_a is not None
        await consumer.ensure_group(shard)

        # Publish both segments to the live Redis Stream shard
        e1 = await publish_segment_to_shard(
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

        # Simulate Worker A reading messages into PEL and dying (`SIGKILL`) before XACK!
        await redis.xreadgroup(
            "nlp",
            "live-worker-A",
            {f"anamnesis:seg:{shard}": ">"},
            count=50,
        )

        # Wait 250ms so Worker A's 200ms lease expires and PEL idle > 100ms
        await asyncio.sleep(0.25)

        # 3. Worker B takes over shard -> fence increments!
        lease_b = await worker_b.try_acquire(shard)
        assert lease_b is not None
        assert lease_b.fence_token > lease_a.fence_token

        # Reclaim & process abandoned PEL entries via real Redis 7 XAUTOCLAIM
        reclaimed = await consumer.reclaim_pending(lease_b)
        assert reclaimed >= 2

        # 4. Zombie Worker A wakes up and tries to commit stale state to real Redis -> REJECTED!
        stale_snap = await state_store.load(session_id)
        stale_attempt = stale_snap.append_segment(
            stale_snap.recent_segments[0],
            fence_token=lease_a.fence_token,
        )
        with pytest.raises(FencingTokenRejectedError):
            await state_store.commit(session_id, stale_attempt)

        # Verify Outbox holds numbered events 1 and 2 in real Redis ZSET
        replayed = await outbox.replay_since(session_id, last_seen_seq=1)
        assert len(replayed) == 1
        assert replayed[0]["outbox_seq"] == 2
        assert replayed[0]["seq"] == 2
        assert e1 != ""
    finally:
        executor.shutdown(wait=True)
        await redis.aclose()
        await engine.dispose()

    # 5. Verify mobile Wi-Fi -> LTE WebSocket reconnect with `last_seen_seq=1` replays event #2!
    from tests.fixtures.fake_deepgram import FakeDeepgramServer

    fake_dg = FakeDeepgramServer()
    app = create_app(settings=settings)
    with TestClient(app) as client:
        user_obj = User(
            id=clinician_id,
            email=f"p3-{clinician_id}@clinic.example",
            password_hash="unused",
            role=UserRole.CLINICIAN,
            discipline=Discipline.PT,
            is_active=True,
            created_at=datetime.now(UTC),
        )
        token, _ = app.state.token_service.create_access_token(user_obj)
        app.state.deepgram_transport_factory = fake_dg.connect

        with client.websocket_connect(f"/v1/ws/sessions/{session_id}") as ws:
            ws.send_json({"type": "auth", "access_token": token, "last_seen_seq": 1})
            received_types: list[str] = []
            replayed_outbox_seqs: list[int] = []
            for _ in range(2):
                msg = ws.receive_json()
                received_types.append(msg["type"])
                if "outbox_seq" in msg:
                    replayed_outbox_seqs.append(int(msg["outbox_seq"]))
            assert "session.ready" in received_types
            assert replayed_outbox_seqs == [2]
            ws.send_json({"type": "finalize"})
            while ws.receive_json()["type"] != "session.ended":
                pass

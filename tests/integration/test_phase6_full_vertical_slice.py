"""Phase 6 Full Vertical Slice live PostgreSQL + Redis end-to-end integration test.

Walks through an entire realistic outpatient PT visit:
  1. Schedule session (`POST /v1/sessions` with `Idempotency-Key`)
  2. Record patient consent + Medicare Part B payer (`POST /v1/sessions/{id}/consent`)
  3. Stream spoken symptom (`"My right knee aches going down stairs."`) -> `M25.561` card
  4. Clinician taps `accept` + `is_primary=True` on `M25.561`
  5. Start timed `97110` Therapeutic Exercise (`0 ms`) -> atomic handoff to `97140` Manual
     Therapy (`1,920,000 ms` = 32m) -> stop at `2,400,000 ms` (40m) with a 2-minute pause
     (`120,000..240,000 ms`) -> `97110` gets `30m`, `97140` gets `8m` = `38m` -> **3 CMS units**!
  6. Verify GiST `int8range` blocks an overlapping edit and valid audited edit keeps `original`
  7. Finalize claim (`version = 1`), verify offline via `anamnesis verify-claim`, then re-finalize
     to prove versioned immutability (`version = 1 -> superseded`, new `version = 2 -> final`)!
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from scripts.build_embeddings import build_and_seed_embeddings
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.cli import main as cli_main
from anamnesis.config import EmitSettings, get_settings
from anamnesis.db.models import (
    BillingLineORM,
    CodeSetORM,
    PatientORM,
    PayerORM,
    SegmentORM,
    SessionPauseORM,
    UserORM,
)
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.enums import Discipline, LineStatus, SpeakerRole, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.gateway.outbox import SessionOutbox
from anamnesis.main import create_app
from anamnesis.nlp.link import ConceptLinker, TwoTierEmbeddingCache
from anamnesis.nlp.pipeline import FastClinicalNlpProcessor, SqlEntityPersistence
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.nlp.retrieve import PostgresHybridRetriever
from anamnesis.security.auth import PasswordService
from anamnesis.security.crypto import EnvelopeCipher, generate_dek
from anamnesis.streaming.consumer import ShardConsumer, SqlSegmentHydrator
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.lease import ShardLeaseManager
from anamnesis.streaming.session_state import FencedSessionStateStore
from anamnesis.streaming.shards import publish_segment_to_shard, shard_for_session

pytestmark = pytest.mark.integration


async def test_full_clinical_and_billing_vertical_slice_end_to_end(tmp_path: Path) -> None:
    settings = get_settings()
    engine = create_oltp_engine(settings)
    redis: Any = create_redis_client(settings)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    executor = InferenceExecutor(max_workers=2)
    pw_svc = PasswordService(time_cost=1, memory_cost=8192, parallelism=1)
    cipher = EnvelopeCipher.from_base64(settings.security.master_kek_b64.get_secret_value())

    clinician_id = new_id()
    patient_id = new_id()
    email = f"p6-slice-{clinician_id}@clinic.example"

    try:
        await build_and_seed_embeddings(engine)

        async with engine.begin() as conn:
            medicare_payer_id = (
                await conn.execute(select(PayerORM.id).where(PayerORM.name == "Medicare Part B"))
            ).scalar_one()
            pt_code_set_id = (
                await conn.execute(
                    select(CodeSetORM.id).where(CodeSetORM.name == "outpatient_pt_default")
                )
            ).scalar_one()

            await conn.execute(
                insert(UserORM).values(
                    id=clinician_id,
                    email=email,
                    password_hash=pw_svc.hash_password("SlicePass123!"),
                    role=UserRole.CLINICIAN,
                    discipline=Discipline.PT,
                    is_active=True,
                )
            )
            await conn.execute(
                insert(PatientORM).values(
                    id=patient_id,
                    external_ref=f"P6-PAT-{patient_id}",
                    payer_id=medicare_payer_id,
                )
            )

        app = create_app(
            settings=settings,
            oltp_engine=engine,
            job_engine=engine,
            redis_client=redis,
        )
        async with app.router.lifespan_context(app):
            app.state.password_service = pw_svc
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Login -> JWT
                login_res = await client.post(
                    "/v1/auth/login",
                    json={"email": email, "password": "SlicePass123!"},
                )
                assert login_res.status_code == 200
                headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

                # 2. Schedule Session + Record Consent with Medicare Part B
                sess_res = await client.post(
                    "/v1/sessions",
                    json={
                        "patient_id": str(patient_id),
                        "code_set_id": str(pt_code_set_id),
                        "discipline": "pt",
                    },
                    headers={**headers, "Idempotency-Key": f"slice-{clinician_id}"},
                )
                assert sess_res.status_code == 201
                session_id_str = sess_res.json()["id"]
                from uuid import UUID

                session_id = UUID(session_id_str)

                consent_res = await client.post(
                    f"/v1/sessions/{session_id_str}/consent",
                    json={"payer_id": str(medicare_payer_id)},
                    headers=headers,
                )
                assert consent_res.status_code == 200

                # 3. Simulate spoken symptom segment + 2-minute session pause (`120s..240s`)
                seg_id = new_id()
                spoken = "My right knee aches going down stairs."
                async with engine.begin() as conn:
                    await conn.execute(
                        insert(SegmentORM).values(
                            id=seg_id,
                            session_id=session_id,
                            seq=1,
                            speaker=1,
                            role=SpeakerRole.PATIENT,
                            start_ms=10_000,
                            end_ms=14_000,
                            text_enc=cipher.encrypt_segment_text(
                                spoken,
                                dek=generate_dek(),
                                session_id=session_id,
                                segment_id=seg_id,
                            ),
                            text_redacted=spoken,
                            asr_conf=0.98,
                        )
                    )
                    await conn.execute(
                        insert(SessionPauseORM).values(
                            id=new_id(),
                            session_id=session_id,
                            start_ms=120_000,
                            end_ms=240_000,
                        )
                    )

                shard = shard_for_session(session_id, settings.redis.shard_count)
                await redis.delete(f"anamnesis:lease:{shard}")
                lease_mgr = ShardLeaseManager(redis, worker_id="p6-slice-worker", ttl_ms=5_000)
                lease = await lease_mgr.try_acquire(shard)
                assert lease is not None

                processor = FastClinicalNlpProcessor(
                    executor,
                    redactor=SessionPhiRedactor(redis=redis),
                    persistence=SqlEntityPersistence(session_factory, cipher),
                    linker=ConceptLinker(cache=TwoTierEmbeddingCache(redis=redis)),
                    retriever=PostgresHybridRetriever(session_factory),
                    emit_settings=EmitSettings(stability_hold_ms=5),
                )
                outbox = SessionOutbox(redis, shard_count=settings.redis.shard_count)
                consumer = ShardConsumer(
                    redis=redis,
                    state_store=FencedSessionStateStore(
                        redis, shard_count=settings.redis.shard_count
                    ),
                    outbox=outbox,
                    hydrator=SqlSegmentHydrator(session_factory),
                    processor=processor,
                    block_ms=20,
                )
                await consumer.ensure_group(shard)
                await consumer.reclaim_pending(lease)
                while await consumer.poll_once(lease) > 0:
                    pass

                await publish_segment_to_shard(
                    redis,
                    session_id=session_id,
                    seq=1,
                    segment_id=seg_id,
                    shard_count=settings.redis.shard_count,
                )
                assert await consumer.poll_once(lease) == 1
                await consumer.drain_stability_timers(
                    lease, now_ms=(time.monotonic_ns() // 1_000_000) + 500
                )
                await lease_mgr.release(lease)

                # 4. Clinician lists suggestion cards -> taps Accept + Primary on `M25.561`
                cards_res = await client.get(
                    f"/v1/sessions/{session_id_str}/suggestions",
                    headers=headers,
                )
                assert cards_res.status_code == 200
                sug_id = cards_res.json()["suggestions"][0]["id"]
                assert cards_res.json()["suggestions"][0]["code"] == "M25.561"

                dec_res = await client.post(
                    f"/v1/sessions/{session_id_str}/suggestions/{sug_id}/decide",
                    json={"decision": "accept", "is_primary": True, "at_ms": 15_000},
                    headers=headers,
                )
                assert dec_res.status_code == 200

                # 5. Start `97110` at 0ms -> handoff to `97140` at 1,920,000ms (32m gross, 30m net)
                s1 = await client.post(
                    f"/v1/sessions/{session_id_str}/services/start",
                    json={"cpt_code": "97110", "start_ms": 0, "source": "detected"},
                    headers=headers,
                )
                assert s1.status_code == 201
                svc1_id = s1.json()["id"]

                # Handoff: starting `97140` at 1,920,000ms auto-closes `97110` at 1,920,000ms!
                s2 = await client.post(
                    f"/v1/sessions/{session_id_str}/services/start",
                    json={"cpt_code": "97140", "start_ms": 1_920_000, "source": "manual"},
                    headers=headers,
                )
                assert s2.status_code == 201
                svc2_id = s2.json()["id"]

                stop2 = await client.post(
                    f"/v1/sessions/{session_id_str}/services/{svc2_id}/stop",
                    json={"end_ms": 2_400_000},
                    headers=headers,
                )
                assert stop2.status_code == 200

                # 6. Editing `97140` backward to overlap `97110` (`1,800,000ms`) -> 409 GiST block!
                overlap_edit = await client.patch(
                    f"/v1/sessions/{session_id_str}/services/{svc2_id}",
                    json={
                        "start_ms": 1_800_000,
                        "end_ms": 2_400_000,
                        "reason": "Attempted overlapping edit",
                    },
                    headers=headers,
                )
                assert overlap_edit.status_code == 409

                # Preview check: 30m (97110) + 8m (97140) = 38m -> 3 CMS units, GP modifier, ptr 1!
                prev_res = await client.get(
                    f"/v1/sessions/{session_id_str}/billing/preview?as_of_ms=2400000",
                    headers=headers,
                )
                assert prev_res.status_code == 200
                prev_json = prev_res.json()
                assert prev_json["total_timed_minutes"] == 38
                assert prev_json["total_timed_units"] == 3
                by_cpt = {ln["cpt_code"]: ln for ln in prev_json["lines"]}
                assert by_cpt["97110"]["units"] == 2
                assert by_cpt["97140"]["units"] == 1
                assert by_cpt["97110"]["modifiers"] == ["GP"]
                assert by_cpt["97110"]["diagnosis_pointers"] == [
                    {"pointer": 1, "icd_code": "M25.561"}
                ]
                assert "minutes_to_next_unit" not in str(prev_json)
                assert svc1_id != svc2_id

                # 7. Finalize Claim Version 1 -> verify offline via `anamnesis verify-claim` CLI!
                fin1 = await client.post(
                    f"/v1/sessions/{session_id_str}/billing/finalize",
                    json={"clinician_attestation": True, "as_of_ms": 2_400_000},
                    headers=headers,
                )
                assert fin1.status_code == 200
                cap1 = fin1.json()
                assert cap1["claim_version"] == 1

                cap_file = tmp_path / "final_claim_v1.json"
                cap_file.write_text(json.dumps(cap1), encoding="utf-8")
                assert cli_main(["verify-claim", str(cap_file)]) == 0

                # Re-finalize after valid edit -> Version 1 becomes SUPERSEDED, Version 2 is FINAL!
                valid_edit = await client.patch(
                    f"/v1/sessions/{session_id_str}/services/{svc2_id}",
                    json={
                        "start_ms": 1_920_000,
                        "end_ms": 2_460_000,
                        "reason": "Included trailing cooldown minute",
                    },
                    headers=headers,
                )
                assert valid_edit.status_code == 200
                assert valid_edit.json()["original"] == {
                    "start_ms": 1_920_000,
                    "end_ms": 2_400_000,
                }

                fin2 = await client.post(
                    f"/v1/sessions/{session_id_str}/billing/finalize",
                    json={"clinician_attestation": True, "as_of_ms": 2_460_000},
                    headers=headers,
                )
                assert fin2.status_code == 200
                assert fin2.json()["claim_version"] == 2

        async with engine.connect() as conn:
            line_versions = (
                await conn.execute(
                    select(BillingLineORM.claim_version, BillingLineORM.status).where(
                        BillingLineORM.session_id == session_id
                    )
                )
            ).all()
            assert any(v == 1 and st == LineStatus.SUPERSEDED for v, st in line_versions)
            assert any(v == 2 and st == LineStatus.FINAL for v, st in line_versions)
    finally:
        executor.shutdown(wait=True)
        await redis.aclose()
        await engine.dispose()

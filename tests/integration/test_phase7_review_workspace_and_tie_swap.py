"""Phase 7 live integration test: Workspace UI, Constrained LLM Review, & CMS Tie Swap."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import httpx
import pytest
from scripts.build_embeddings import build_and_seed_embeddings
from sqlalchemy import insert, select

from anamnesis.billing.ncci import verify_claim_capsule
from anamnesis.config import get_settings
from anamnesis.db.models import (
    CandidateORM,
    CodeSetORM,
    EntityORM,
    PatientORM,
    PayerORM,
    SegmentORM,
    SuggestionORM,
    UserORM,
)
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.enums import (
    CardStatus,
    CodeSystem,
    CtxStatus,
    Discipline,
    SpeakerRole,
    UserRole,
)
from anamnesis.domain.ids import new_id
from anamnesis.main import create_app
from anamnesis.security.auth import PasswordService
from anamnesis.security.crypto import EnvelopeCipher, generate_dek

pytestmark = pytest.mark.integration


async def test_phase7_workspace_constrained_review_manual_recall_and_tie_swap() -> None:
    settings = get_settings()
    engine = create_oltp_engine(settings)
    redis: Any = create_redis_client(settings)
    pw_svc = PasswordService(time_cost=1, memory_cost=8192, parallelism=1)
    cipher = EnvelopeCipher.from_base64(settings.security.master_kek_b64.get_secret_value())

    clinician_id = new_id()
    patient_id = new_id()
    email = f"p7-rev-{clinician_id}@clinic.example"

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
                    password_hash=pw_svc.hash_password("Phase7Pass!"),
                    role=UserRole.CLINICIAN,
                    discipline=Discipline.PT,
                    is_active=True,
                )
            )
            await conn.execute(
                insert(PatientORM).values(
                    id=patient_id,
                    external_ref=f"P7-PAT-{patient_id}",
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
                # 1. Verify Ambient 3-Zone Clinician Workspace HTML + static assets serve cleanly
                ws_page = await client.get("/workspace")
                assert ws_page.status_code == 200
                assert "Kymograph Session Ribbon" in ws_page.text
                css_res = await client.get("/web/src/styles/ambient.css")
                assert css_res.status_code == 200
                js_res = await client.get("/web/src/workspace/app.js")
                assert js_res.status_code == 200

                # 2. Authenticate + Schedule + Consent Session
                login_res = await client.post(
                    "/v1/auth/login",
                    json={"email": email, "password": "Phase7Pass!"},
                )
                assert login_res.status_code == 200
                headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

                sess_res = await client.post(
                    "/v1/sessions",
                    json={
                        "patient_id": str(patient_id),
                        "code_set_id": str(pt_code_set_id),
                        "discipline": "pt",
                    },
                    headers={**headers, "Idempotency-Key": f"p7-{clinician_id}"},
                )
                assert sess_res.status_code == 201
                session_id_str = sess_res.json()["id"]
                session_id = UUID(session_id_str)

                consent_res = await client.post(
                    f"/v1/sessions/{session_id_str}/consent",
                    json={"payer_id": str(medicare_payer_id)},
                    headers=headers,
                )
                assert consent_res.status_code == 200

                # 3. Seed 2 segments + entities + candidates (M25.561 accepted; M54.50 unreviewed)
                seg1_id = new_id()
                seg2_id = new_id()
                ent1_id = new_id()
                ent2_id = new_id()
                t1 = "My right knee aches going down stairs."
                t2 = "Also lower back pain after standing."
                dek = generate_dek()

                async with engine.begin() as conn:
                    await conn.execute(
                        insert(SegmentORM).values(
                            [
                                {
                                    "id": seg1_id,
                                    "session_id": session_id,
                                    "seq": 1,
                                    "speaker": 1,
                                    "role": SpeakerRole.PATIENT,
                                    "start_ms": 10_000,
                                    "end_ms": 15_000,
                                    "text_enc": cipher.encrypt_segment_text(
                                        t1,
                                        dek=dek,
                                        session_id=session_id,
                                        segment_id=seg1_id,
                                    ),
                                    "text_redacted": t1,
                                    "asr_conf": 0.98,
                                },
                                {
                                    "id": seg2_id,
                                    "session_id": session_id,
                                    "seq": 2,
                                    "speaker": 1,
                                    "role": SpeakerRole.PATIENT,
                                    "start_ms": 20_000,
                                    "end_ms": 25_000,
                                    "text_enc": cipher.encrypt_segment_text(
                                        t2,
                                        dek=dek,
                                        session_id=session_id,
                                        segment_id=seg2_id,
                                    ),
                                    "text_redacted": t2,
                                    "asr_conf": 0.97,
                                },
                            ]
                        )
                    )
                    await conn.execute(
                        insert(EntityORM).values(
                            [
                                {
                                    "id": ent1_id,
                                    "session_id": session_id,
                                    "segment_id": seg1_id,
                                    "char_start": 3,
                                    "char_end": 28,
                                    "span_text": "right knee aches going down",
                                    "entity_type": "SYMPTOM",
                                    "ctx_status": CtxStatus.AFFIRMED,
                                    "eligible": True,
                                    "cui": "C0231685",
                                },
                                {
                                    "id": ent2_id,
                                    "session_id": session_id,
                                    "segment_id": seg2_id,
                                    "char_start": 5,
                                    "char_end": 20,
                                    "span_text": "lower back pain",
                                    "entity_type": "SYMPTOM",
                                    "ctx_status": CtxStatus.AFFIRMED,
                                    "eligible": True,
                                    "cui": "C0024031",
                                },
                            ]
                        )
                    )
                    await conn.execute(
                        insert(CandidateORM).values(
                            [
                                {
                                    "id": new_id(),
                                    "entity_id": ent1_id,
                                    "code_system": CodeSystem.ICD10CM,
                                    "code": "M25.561",
                                    "map_hit": True,
                                    "lex_rank": 1,
                                    "dense_rank": 1,
                                    "fused": 0.04,
                                    "rerank": 2.4,
                                    "calibrated": 0.91,
                                },
                                {
                                    "id": new_id(),
                                    "entity_id": ent2_id,
                                    "code_system": CodeSystem.ICD10CM,
                                    "code": "M54.50",
                                    "map_hit": True,
                                    "lex_rank": 1,
                                    "dense_rank": 1,
                                    "fused": 0.038,
                                    "rerank": 1.9,
                                    "calibrated": 0.83,
                                },
                            ]
                        )
                    )
                    await conn.execute(
                        insert(SuggestionORM).values(
                            id=new_id(),
                            session_id=session_id,
                            code_system=CodeSystem.ICD10CM,
                            code="M25.561",
                            confidence=0.91,
                            status=CardStatus.ACCEPTED,
                            is_primary=True,
                            evidence_segment_id=seg1_id,
                            evidence_start=3,
                            evidence_end=28,
                            evidence_quote="right knee aches going down",
                        )
                    )

                # 4. Fetch transcript with entities
                tx_res = await client.get(
                    f"/v1/sessions/{session_id_str}/transcript",
                    headers=headers,
                )
                assert tx_res.status_code == 200
                assert tx_res.json()["count"] == 2
                assert len(tx_res.json()["segments"][0]["entities"]) == 1

                # 5. Run Constrained Post-Visit LLM Review -> surfaces M54.50 in Hallucination Cage!
                rev_res = await client.get(
                    f"/v1/sessions/{session_id_str}/review",
                    headers=headers,
                )
                assert rev_res.status_code == 200
                rev_json = rev_res.json()
                caged_codes = [f["code"] for f in rev_json["llm_review_findings"]]
                assert "M54.50" in caged_codes
                unreviewed_codes = [u["code"] for u in rev_json["unreviewed_cards"]]
                assert "M54.50" in unreviewed_codes

                # 6. Manual Recall Code Addition (`POST /v1/sessions/{id}/codes`)
                manual_res = await client.post(
                    f"/v1/sessions/{session_id_str}/codes",
                    json={
                        "code_system": "icd10cm",
                        "code": "M54.2",
                        "is_primary": False,
                        "evidence_segment_id": str(seg2_id),
                        "evidence_quote": "Clinician noted cervical tightness",
                        "at_ms": 25_000,
                    },
                    headers=headers,
                )
                assert manual_res.status_code == 201
                assert manual_res.json()["code"] == "M54.2"
                assert manual_res.json()["status"] == "accepted"

                # 7. Create 3 tied 10m timed services (`97110`, `97140`, `97530` = 30m -> 2 units)
                await client.post(
                    f"/v1/sessions/{session_id_str}/services/start",
                    json={"cpt_code": "97110", "start_ms": 0, "source": "manual"},
                    headers=headers,
                )
                await client.post(
                    f"/v1/sessions/{session_id_str}/services/start",
                    json={"cpt_code": "97140", "start_ms": 600_000, "source": "manual"},
                    headers=headers,
                )
                s3 = await client.post(
                    f"/v1/sessions/{session_id_str}/services/start",
                    json={"cpt_code": "97530", "start_ms": 1_200_000, "source": "manual"},
                    headers=headers,
                )
                svc3_id = s3.json()["id"]
                await client.post(
                    f"/v1/sessions/{session_id_str}/services/{svc3_id}/stop",
                    json={"end_ms": 1_800_000},
                    headers=headers,
                )

                # Default tie-break gives units to 97110 and 97140
                prev_before = await client.get(
                    f"/v1/sessions/{session_id_str}/billing/preview?as_of_ms=1800000",
                    headers=headers,
                )
                assert prev_before.status_code == 200
                codes_before = sorted(ln["cpt_code"] for ln in prev_before.json()["lines"])
                assert codes_before == ["97110", "97140"]

                # Clinician taps 1-tap CMS tie-break swap to prioritize 97530 & 97140!
                swap_res = await client.post(
                    f"/v1/sessions/{session_id_str}/billing/swap-tie",
                    json={"preferred_tie_codes": ["97530", "97140", "97110"]},
                    headers=headers,
                )
                assert swap_res.status_code == 200
                codes_after = sorted(ln["cpt_code"] for ln in swap_res.json()["lines"])
                assert codes_after == ["97140", "97530"]

                # Finalize claim and verify offline Claim Time-Capsule hash & math match!
                fin_res = await client.post(
                    f"/v1/sessions/{session_id_str}/billing/finalize",
                    json={"clinician_attestation": True, "as_of_ms": 1_800_000},
                    headers=headers,
                )
                assert fin_res.status_code == 200
                capsule = fin_res.json()
                assert capsule["preferred_tie_codes"] == ["97530", "97140", "97110"]
                ver = verify_claim_capsule(capsule)
                assert ver.valid is True
    finally:
        await redis.aclose()
        await engine.dispose()

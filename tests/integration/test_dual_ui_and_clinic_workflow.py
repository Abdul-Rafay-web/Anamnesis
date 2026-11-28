"""Dual-UI (Landing / + Clinical App /app) and live end-to-end clinic workflow integration test."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from scripts.build_embeddings import build_and_seed_embeddings
from scripts.seed_clinic import seed_default_clinic

from anamnesis.config import get_settings
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.ids import new_id
from anamnesis.main import create_app
from anamnesis.security.auth import PasswordService

pytestmark = pytest.mark.integration


async def test_dual_ui_assets_and_end_to_end_authenticated_clinical_app_flow() -> None:
    settings = get_settings()
    engine = create_oltp_engine(settings)
    redis: Any = create_redis_client(settings)
    pw_svc = PasswordService(time_cost=1, memory_cost=8192, parallelism=1)

    try:
        await build_and_seed_embeddings(engine)
        await seed_default_clinic(engine)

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
                # 1. Verify UI 1 (Landing Page /) & UI 2 (Clinical App /app) + design assets
                landing_res = await client.get("/")
                assert landing_res.status_code == 200
                assert "Listen to the patient." in landing_res.text

                app_res = await client.get("/app")
                assert app_res.status_code == 200
                assert "Quiet intelligence at the treatment table." in app_res.text
                assert "deepgramModal" not in app_res.text
                assert "Deepgram" not in app_res.text
                assert "Audit Ledger" not in app_res.text
                assert "capsuleJsonPre" not in app_res.text
                assert "visitRecordingClock" in app_res.text
                assert "activeActivityClock" in app_res.text
                assert "soapSubjective" in app_res.text
                assert "signoffBillLines" in app_res.text

                for asset in (
                    "/web/src/styles/tokens.css",
                    "/web/src/styles/landing.css",
                    "/web/src/styles/app.css",
                    "/web/src/landing/landing.js",
                    "/web/src/app/clinical_app.js",
                    "/web/src/audio/pcm16_worklet.js",
                ):
                    r = await client.get(asset)
                    assert r.status_code == 200
                    if asset.endswith("pcm16_worklet.js"):
                        assert "anamnesis-pcm16-worklet" in r.text

                # 2. Provision a fresh clinician account via POST /v1/auth/register
                unique_email = f"ui-clin-{new_id()}@meridianrehab.org"
                reg_res = await client.post(
                    "/v1/auth/register",
                    json={
                        "email": unique_email,
                        "password": "ClinicPassword2026!",
                        "discipline": "pt",
                    },
                )
                assert reg_res.status_code == 201
                headers = {"Authorization": f"Bearer {reg_res.json()['access_token']}"}

                # 3. Bootstrap clinic metadata (payers, code sets, patients, ASR status)
                boot = await client.get("/v1/clinic/bootstrap", headers=headers)
                assert boot.status_code == 200
                boot_json = boot.json()
                assert "asr_status" in boot_json
                assert "deepgram_configured" in boot_json["asr_status"]
                assert "deepgram_model" in boot_json["asr_status"]
                medicare = next(p for p in boot_json["payers"] if p["name"] == "Medicare Part B")
                pt_cs = next(
                    cs for cs in boot_json["code_sets"] if cs["name"] == "outpatient_pt_default"
                )

                # 3b. Runtime Deepgram key update via POST /v1/clinic/deepgram-key
                dg_cfg = await client.post(
                    "/v1/clinic/deepgram-key",
                    json={"api_key": "dg-test-runtime-key-123456", "model": "nova-3-medical"},
                    headers=headers,
                )
                assert dg_cfg.status_code == 200
                assert dg_cfg.json()["deepgram_configured"] is True
                assert dg_cfg.json()["deepgram_model"] == "nova-3-medical"
                boot_after_dg = (await client.get("/v1/clinic/bootstrap", headers=headers)).json()
                assert boot_after_dg["asr_status"]["deepgram_configured"] is True

                # 4. Register opaque patient MRN, schedule visit, record mandatory consent
                mrn = f"MRN-{str(new_id())[-8:].upper()}"
                pat_res = await client.post(
                    "/v1/clinic/patients",
                    json={"external_ref": mrn, "payer_id": medicare["id"]},
                    headers=headers,
                )
                assert pat_res.status_code == 201
                patient_id = pat_res.json()["id"]

                sess_res = await client.post(
                    "/v1/sessions",
                    json={
                        "patient_id": patient_id,
                        "payer_id": medicare["id"],
                        "code_set_id": pt_cs["id"],
                        "discipline": "pt",
                    },
                    headers={**headers, "Idempotency-Key": f"ui-flow-{patient_id}"},
                )
                assert sess_res.status_code == 201
                session_id = sess_res.json()["id"]

                cons_res = await client.post(
                    f"/v1/sessions/{session_id}/consent",
                    json={"payer_id": medicare["id"], "consent_method": "verbal_recorded"},
                    headers=headers,
                )
                assert cons_res.status_code == 200

                # 5. Live Utterances -> AES-GCM + PHI Redaction + Phase 4/5 NLP + Service Detector
                u1 = await client.post(
                    f"/v1/sessions/{session_id}/utterance",
                    json={
                        "role": "clinician",
                        "text": "Hi Ahmad, any numbness or tingling in your leg today?",
                        "start_ms": 0,
                        "end_ms": 4_000,
                    },
                    headers=headers,
                )
                assert u1.status_code == 201
                assert "<PERSON_1>" in u1.json()["text_redacted"]
                assert "Ahmad" not in u1.json()["text_redacted"]

                u2 = await client.post(
                    f"/v1/sessions/{session_id}/utterance",
                    json={
                        "role": "patient",
                        "text": "Nahi, no numbness, bas my right knee aches going down stairs.",
                        "start_ms": 4_500,
                        "end_ms": 9_000,
                    },
                    headers=headers,
                )
                assert u2.status_code == 201
                emitted_codes = [c["code"] for c in u2.json()["emitted_cards"]]
                assert "M25.561" in emitted_codes

                u3 = await client.post(
                    f"/v1/sessions/{session_id}/utterance",
                    json={
                        "role": "clinician",
                        "text": "Let's start therapeutic exercise quad sets now.",
                        "start_ms": 10_000,
                        "end_ms": 14_000,
                    },
                    headers=headers,
                )
                assert u3.status_code == 201
                assert u3.json()["service_proposal"]["cpt_code"] == "97110"

                # 5b. Inline Deepgram segment analysis + 1-tap speaker role toggle
                seg2_id = u2.json()["segment_id"]
                role_res = await client.patch(
                    f"/v1/sessions/{session_id}/segments/{seg2_id}/role",
                    json={"role": "patient"},
                    headers=headers,
                )
                assert role_res.status_code == 200
                assert role_res.json()["role"] == "patient"

                analyze_res = await client.post(
                    f"/v1/sessions/{session_id}/segments/{seg2_id}/analyze",
                    headers=headers,
                )
                assert analyze_res.status_code == 200
                assert analyze_res.json()["segment_id"] == seg2_id
                assert "M25.561" in [c["code"] for c in analyze_res.json()["emitted_cards"]]

                # 6. Pause & Resume + Audit Ledger verification
                p_res = await client.post(
                    f"/v1/sessions/{session_id}/pause",
                    json={"at_ms": 60_000},
                    headers=headers,
                )
                assert p_res.status_code == 200
                r_res = await client.post(
                    f"/v1/sessions/{session_id}/resume",
                    json={"at_ms": 180_000},
                    headers=headers,
                )
                assert r_res.status_code == 200

                audit_res = await client.get("/v1/clinic/audit", headers=headers)
                assert audit_res.status_code == 200
                actions = {ev["action"] for ev in audit_res.json()["events"]}
                assert "session.created" in actions
                assert "session.consent_recorded" in actions
                assert "session.paused" in actions

                # 7. Sign-Off SOAP Note + Itemized Billing Summary endpoint
                soap_res = await client.post(
                    f"/v1/sessions/{session_id}/soap-note",
                    json={"as_of_ms": 180_000},
                    headers=headers,
                )
                assert soap_res.status_code == 200
                soap_json = soap_res.json()
                assert soap_json["soap"]["subjective"]
                assert soap_json["soap"]["objective"]
                assert soap_json["soap"]["assessment"]
                assert soap_json["soap"]["plan"]
                assert any(d["code"] == "M25.561" for d in soap_json["diagnoses"])
                assert "estimated_total_usd" in soap_json["billing"]
    finally:
        await redis.aclose()
        await engine.dispose()

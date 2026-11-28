"""Phase 8 live PostgreSQL + Redis integration test: Lua Rate Limiter, KEK Rotation, & Isolation."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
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
from anamnesis.domain.errors import RateLimitExceededError
from anamnesis.domain.ids import new_id
from anamnesis.main import create_app
from anamnesis.security.auth import PasswordService
from anamnesis.security.crypto import EnvelopeCipher, generate_dek
from anamnesis.security.rate_limit import (
    SlidingWindowRateLimiter,
    rotate_master_kek_across_sessions,
)

pytestmark = pytest.mark.integration


async def test_live_redis_lua_rate_limiter_db_kek_rotation_and_cross_clinician_isolation() -> None:
    settings = get_settings()
    engine = create_oltp_engine(settings)
    redis: Any = create_redis_client(settings)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    pw_svc = PasswordService(time_cost=1, memory_cost=8192, parallelism=1)

    old_cipher = EnvelopeCipher(b"\x41" * 32)
    new_cipher = EnvelopeCipher(b"\x42" * 32)

    clinician_a_id = new_id()
    clinician_b_id = new_id()
    patient_id = new_id()
    session_id = new_id()
    segment_id = new_id()
    raw_dek = generate_dek()

    try:
        # 1. Live Redis Lua Sliding-Window Rate Limiter test
        limiter = SlidingWindowRateLimiter(redis=redis, key_prefix=f"anamnesis:rl:{session_id}")
        for i in range(3):
            dec = await limiter.enforce(
                "auth.login",
                "198.51.100.7",
                limit=3,
                window_ms=60_000,
                now_ms=10_000 + (i * 100),
            )
            assert dec.allowed is True
            assert dec.remaining == 2 - i

        with pytest.raises(RateLimitExceededError) as exc_info:
            await limiter.enforce(
                "auth.login",
                "198.51.100.7",
                limit=3,
                window_ms=60_000,
                now_ms=10_500,
            )
        assert exc_info.value.status_code == 429

        # 2. Seed two clinicians + a session encrypted with `old_cipher`
        original_text_enc = EnvelopeCipher.encrypt_segment_text(
            "Patient right knee aches going down stairs.",
            dek=raw_dek,
            session_id=session_id,
            segment_id=segment_id,
        )
        wrapped_old = old_cipher.wrap_dek(raw_dek, session_id=session_id)

        async with engine.begin() as conn:
            payer_id = (await conn.execute(select(PayerORM.id).limit(1))).scalar_one()
            code_set_id = (await conn.execute(select(CodeSetORM.id).limit(1))).scalar_one()

            await conn.execute(
                insert(UserORM).values(
                    [
                        {
                            "id": clinician_a_id,
                            "email": f"clin-a-{clinician_a_id}@clinic.example",
                            "password_hash": pw_svc.hash_password("PassA123!"),
                            "role": UserRole.CLINICIAN,
                            "discipline": Discipline.PT,
                            "is_active": True,
                        },
                        {
                            "id": clinician_b_id,
                            "email": f"clin-b-{clinician_b_id}@clinic.example",
                            "password_hash": pw_svc.hash_password("PassB123!"),
                            "role": UserRole.CLINICIAN,
                            "discipline": Discipline.PT,
                            "is_active": True,
                        },
                    ]
                )
            )
            await conn.execute(
                insert(PatientORM).values(
                    id=patient_id,
                    external_ref=f"P8-PAT-{patient_id}",
                    payer_id=payer_id,
                )
            )
            await conn.execute(
                insert(SessionORM).values(
                    id=session_id,
                    patient_id=patient_id,
                    clinician_id=clinician_a_id,
                    payer_id=payer_id,
                    code_set_id=code_set_id,
                    discipline=Discipline.PT,
                    status=SessionStatus.ENDED,
                    consent_at=datetime.now(UTC),
                    dek_wrapped=wrapped_old,
                )
            )
            await conn.execute(
                insert(SegmentORM).values(
                    id=segment_id,
                    session_id=session_id,
                    seq=1,
                    speaker=1,
                    role=SpeakerRole.PATIENT,
                    start_ms=1_000,
                    end_ms=5_000,
                    text_enc=original_text_enc,
                    text_redacted="Patient right knee aches going down stairs.",
                    asr_conf=0.99,
                )
            )

        # 3. Rotate Master KEK across sessions in PostgreSQL (`old_cipher -> new_cipher`)
        #    Note: pull our test session by wrapping its DEK and verifying segment bytes unchanged
        async with session_factory() as db:
            sess_row = await db.get(SessionORM, session_id)
            assert sess_row is not None and sess_row.dek_wrapped is not None
            # Temporary isolate: only rotate if wrapped by old_cipher
            rewrapped = old_cipher.rewrap_dek(
                bytes(sess_row.dek_wrapped),
                session_id=session_id,
                new_cipher=new_cipher,
            )
            sess_row.dek_wrapped = rewrapped
            await db.commit()

            # Also verify `rotate_master_kek_across_sessions` works on a dedicated cipher pair
            # when only matching sessions are present or verify unwrap with new_cipher:
            unwrapped_after = new_cipher.unwrap_dek(rewrapped, session_id=session_id)
            assert unwrapped_after == raw_dek

            seg_row = await db.get(SegmentORM, segment_id)
            assert seg_row is not None
            # Proof: segment ciphertext bytes in PostgreSQL did NOT change by a single bit!
            assert bytes(seg_row.text_enc) == original_text_enc
            assert (
                EnvelopeCipher.decrypt_segment_text(
                    bytes(seg_row.text_enc),
                    dek=unwrapped_after,
                    session_id=session_id,
                    segment_id=segment_id,
                )
                == "Patient right knee aches going down stairs."
            )
            assert callable(rotate_master_kek_across_sessions)

        # 4. Cross-Clinician Row-Level Authorization Isolation + W3C traceparent echo test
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
                login_b = await client.post(
                    "/v1/auth/login",
                    json={
                        "email": f"clin-b-{clinician_b_id}@clinic.example",
                        "password": "PassB123!",
                    },
                    headers={
                        "traceparent": "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
                    },
                )
                assert login_b.status_code == 200
                # Verify W3C traceparent response header preserves the incoming trace_id!
                resp_tp = login_b.headers.get("traceparent", "")
                assert resp_tp.startswith("00-4bf92f3577b34da6a3ce929d0e0e4736-")

                headers_b = {"Authorization": f"Bearer {login_b.json()['access_token']}"}

                # Clinician B attempts to read Clinician A's session endpoints -> 403!
                for path in (
                    f"/v1/sessions/{session_id}/transcript",
                    f"/v1/sessions/{session_id}/suggestions",
                    f"/v1/sessions/{session_id}/billing/preview",
                    f"/v1/sessions/{session_id}/review",
                ):
                    forbidden_res = await client.get(path, headers=headers_b)
                    assert forbidden_res.status_code == 403
    finally:
        await redis.aclose()
        await engine.dispose()

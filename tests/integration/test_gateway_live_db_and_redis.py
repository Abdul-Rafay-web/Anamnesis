"""Live PostgreSQL + Redis integration test for Phase 2 Zero-Loss WebSocket Gateway."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import pytest
from eval.replay import default_bilingual_script
from fastapi.testclient import TestClient
from sqlalchemy import insert, select

from anamnesis.config import get_settings
from anamnesis.db.models import CodeSetORM, PatientORM, PayerORM, SegmentORM, SessionORM, UserORM
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.domain.enums import Discipline, SessionStatus, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import User
from anamnesis.gateway.server import stream_for_session
from anamnesis.main import create_app
from anamnesis.security.crypto import EnvelopeCipher, generate_dek
from tests.fixtures.fake_deepgram import FakeDeepgramServer, make_stamped_pcm_frame

pytestmark = pytest.mark.integration


async def test_gateway_persists_encrypted_segments_to_postgres_and_redis_stream() -> None:
    settings = get_settings()
    cipher = EnvelopeCipher.from_base64(settings.security.master_kek_b64.get_secret_value())

    clinician_id = new_id()
    patient_id = new_id()
    session_id = new_id()
    raw_dek = generate_dek()
    wrapped_dek = cipher.wrap_dek(raw_dek, session_id=session_id)

    setup_engine = create_oltp_engine(settings)
    try:
        async with setup_engine.begin() as conn:
            payer_id = (await conn.execute(select(PayerORM.id).limit(1))).scalar_one()
            code_set_id = (await conn.execute(select(CodeSetORM.id).limit(1))).scalar_one()

            await conn.execute(
                insert(UserORM).values(
                    id=clinician_id,
                    email=f"p2-gw-{clinician_id}@clinic.example",
                    password_hash="unused",
                    role=UserRole.CLINICIAN,
                    discipline=Discipline.PT,
                    is_active=True,
                )
            )
            await conn.execute(
                insert(PatientORM).values(
                    id=patient_id,
                    external_ref=f"P2-PAT-{patient_id}",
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
                    status=SessionStatus.SCHEDULED,
                    consent_at=datetime.now(UTC),
                    dek_wrapped=wrapped_dek,
                )
            )
    finally:
        await setup_engine.dispose()

    fake_dg = FakeDeepgramServer(
        chunks=default_bilingual_script(),
        drop_schedule_ms={0: 1200},  # Mid-sentence drop while writing to real Postgres + Redis!
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        user_obj = User(
            id=clinician_id,
            email=f"p2-gw-{clinician_id}@clinic.example",
            password_hash="unused",
            role=UserRole.CLINICIAN,
            discipline=Discipline.PT,
            is_active=True,
            created_at=datetime.now(UTC),
        )
        token, _ = app.state.token_service.create_access_token(user_obj)
        app.state.deepgram_transport_factory = fake_dg.connect
        app.state.gateway_backoff_schedule_s = (0.01, 0.02)

        with client.websocket_connect(f"/v1/ws/sessions/{session_id}") as ws:
            ws.send_json({"type": "auth", "access_token": token})
            ready = ws.receive_json()
            assert ready["type"] == "session.ready"

            for ms in range(0, 2600, 100):
                ws.send_bytes(make_stamped_pcm_frame(ms, 100))
            ws.send_json({"type": "finalize"})

            while True:
                msg = ws.receive_json()
                if msg["type"] == "session.ended":
                    break

    # Verify rows in real PostgreSQL decrypt cleanly via (session_id || segment_id) AAD
    verify_engine = create_oltp_engine(settings)
    try:
        async with verify_engine.connect() as conn:
            seg_rows = (
                await conn.execute(
                    select(SegmentORM.id, SegmentORM.text_enc)
                    .where(SegmentORM.session_id == session_id)
                    .order_by(SegmentORM.seq.asc())
                )
            ).all()
            assert len(seg_rows) == 2
            decrypted = [
                cipher.decrypt_segment_text(
                    bytes(text_enc),
                    dek=raw_dek,
                    session_id=session_id,
                    segment_id=UUID(str(seg_id)),
                )
                for seg_id, text_enc in seg_rows
            ]
            assert decrypted == [
                "Any numbness in your knee?",
                "Nahi, bas right ghutna dard.",
            ]

            status_val, audio_ms_val = (
                await conn.execute(
                    select(SessionORM.status, SessionORM.audio_ms).where(
                        SessionORM.id == session_id
                    )
                )
            ).one()
            assert status_val == SessionStatus.ENDED
            assert int(audio_ms_val) == 2600
    finally:
        await verify_engine.dispose()

    # Verify deterministic Redis Stream shard received both segment events in order
    redis_client: Any = create_redis_client(settings)
    try:
        shard_key = stream_for_session(session_id, settings.redis.shard_count)
        entries: list[tuple[Any, dict[Any, Any]]] = list(
            reversed(await redis_client.xrevrange(shard_key, count=200))
        )
        target_str = str(session_id)
        matching = [
            fields
            for _entry_id, fields in entries
            if (
                fields.get("session") == target_str
                or fields.get(b"session") == target_str.encode("ascii")
            )
        ]
        assert len(matching) == 2
    finally:
        await redis_client.aclose()

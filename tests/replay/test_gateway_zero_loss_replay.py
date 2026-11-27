"""End-to-end Gateway WebSocket tests: zero-loss socket drop, KeepAlive, auth & fallback."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from eval.replay import InMemoryGatewayStore, _NoopEngine, _ReplayRedis, run_offline_replay
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from anamnesis.domain.enums import Discipline, SessionStatus, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import Session, User
from anamnesis.gateway.fallback_sink import InMemoryObjectStorage
from anamnesis.main import create_app
from anamnesis.security.crypto import generate_dek
from tests.fixtures.fake_deepgram import FakeDeepgramServer, make_stamped_pcm_frame


def test_zero_word_loss_across_mid_sentence_deepgram_socket_kill() -> None:
    """Kill Deepgram socket mid-utterance at 1200ms and prove 0 lost or duplicated words."""
    baseline = run_offline_replay(chaos_drop_ms=None)
    with_chaos = run_offline_replay(chaos_drop_ms=1200)

    assert baseline.reconnects == 0
    assert with_chaos.reconnects >= 1

    # Exact same 2 speaker turns, exact same words, zero duplicates!
    assert [t["text"] for t in with_chaos.final_turns] == [
        "Any numbness in your knee?",
        "Nahi, bas right ghutna dard.",
    ]
    assert [t["text"] for t in baseline.final_turns] == [t["text"] for t in with_chaos.final_turns]
    assert with_chaos.final_turns[0]["role"] == "clinician"
    assert with_chaos.final_turns[1]["role"] == "patient"
    assert set(with_chaos.final_turns[1]["urdu_cues"]) == {"nahi", "bas", "ghutna", "dard"}

    # Every finalized turn was encrypted in DB and published to the deterministic Redis shard
    assert len(with_chaos.persisted_segments) == 2
    assert len(with_chaos.stream_events) == 2
    assert len(with_chaos.role_prompts) == 1


def test_websocket_rejects_jwt_in_query_params_and_sends_pause_keepalives() -> None:
    fake_dg = FakeDeepgramServer()
    fake_redis = _ReplayRedis()
    noop_engine: Any = _NoopEngine()
    app = create_app(oltp_engine=noop_engine, job_engine=noop_engine, redis_client=fake_redis)

    clinician = User(
        id=new_id(),
        email="pt@anamnesis.dev",
        password_hash="unused",
        role=UserRole.CLINICIAN,
        discipline=Discipline.PT,
        is_active=True,
        created_at=datetime.now(UTC),
    )
    session_id = new_id()

    with TestClient(app) as client:
        token, _ = app.state.token_service.create_access_token(clinician)
        wrapped_dek = app.state.envelope_cipher.wrap_dek(generate_dek(), session_id=session_id)
        sess = Session(
            id=session_id,
            patient_id=new_id(),
            clinician_id=clinician.id,
            payer_id=new_id(),
            code_set_id=new_id(),
            discipline=Discipline.PT,
            status=SessionStatus.SCHEDULED,
            consent_at=datetime.now(UTC),
            dek_wrapped=wrapped_dek,
        )
        app.state.gateway_store = InMemoryGatewayStore(sess)
        app.state.deepgram_transport_factory = fake_dg.connect
        app.state.gateway_keepalive_interval_s = 0.03

        # 1. Passing ?token=... in URL MUST be rejected with 1008 Policy Violation!
        with (
            pytest.raises(WebSocketDisconnect) as exc_info,
            client.websocket_connect(f"/v1/ws/sessions/{session_id}?token={token}") as ws,
        ):
            ws.receive_json()
        assert exc_info.value.code == 1008

        # 2. Pause -> verify KeepAlive frames sent -> confirm speaker -> resume -> finalize
        import time

        with client.websocket_connect(f"/v1/ws/sessions/{session_id}") as ws:
            ws.send_json({"type": "auth", "access_token": token})
            assert ws.receive_json()["type"] == "session.ready"

            ws.send_json({"type": "pause"})
            assert ws.receive_json()["type"] == "session.paused"
            time.sleep(0.09)

            ws.send_json({"type": "resume"})
            assert ws.receive_json()["type"] == "session.resumed"

            ws.send_json({"type": "speaker.confirm", "clinician_speaker": 1})
            role_ack = ws.receive_json()
            assert role_ack["type"] == "speaker.roles_updated"
            assert role_ack["speaker_roles"]["1"] == "clinician"

            ws.send_json({"type": "finalize"})
            assert ws.receive_json()["type"] == "session.ended"

        assert fake_dg.keepalive_count >= 1
        assert fake_dg.finalize_count >= 1
        assert fake_dg.close_stream_count >= 1


def test_prolonged_deepgram_outage_buffers_encrypted_audio_to_fallback_storage() -> None:
    fake_dg = FakeDeepgramServer(fail_connect_attempts=99)
    fake_redis = _ReplayRedis()
    noop_engine: Any = _NoopEngine()
    app = create_app(oltp_engine=noop_engine, job_engine=noop_engine, redis_client=fake_redis)

    clinician = User(
        id=new_id(),
        email="pt@anamnesis.dev",
        password_hash="unused",
        role=UserRole.CLINICIAN,
        discipline=Discipline.PT,
        is_active=True,
        created_at=datetime.now(UTC),
    )
    session_id = new_id()
    fallback_store = InMemoryObjectStorage()

    with TestClient(app) as client:
        token, _ = app.state.token_service.create_access_token(clinician)
        wrapped_dek = app.state.envelope_cipher.wrap_dek(generate_dek(), session_id=session_id)
        sess = Session(
            id=session_id,
            patient_id=new_id(),
            clinician_id=clinician.id,
            payer_id=new_id(),
            code_set_id=new_id(),
            discipline=Discipline.PT,
            status=SessionStatus.SCHEDULED,
            consent_at=datetime.now(UTC),
            dek_wrapped=wrapped_dek,
        )
        app.state.gateway_store = InMemoryGatewayStore(sess)
        app.state.deepgram_transport_factory = fake_dg.connect
        app.state.fallback_storage = fallback_store
        app.state.gateway_backoff_schedule_s = (0.01, 0.01)
        app.state.gateway_max_outage_seconds = 0.03

        with client.websocket_connect(f"/v1/ws/sessions/{session_id}") as ws:
            ws.send_json({"type": "auth", "access_token": token})
            first = ws.receive_json()
            second = ws.receive_json()
            events = {first["type"], second["type"]}
            assert "gateway.degraded" in events
            assert "session.ready" in events

            ws.send_bytes(make_stamped_pcm_frame(0, 100))
            ws.send_bytes(make_stamped_pcm_frame(100, 100))
            ws.send_json({"type": "finalize"})
            assert ws.receive_json()["type"] == "session.ended"

    assert len(fallback_store.objects) == 2

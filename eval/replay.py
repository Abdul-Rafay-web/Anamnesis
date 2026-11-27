"""Deterministic & real-time audio replay harness for Gateway + Deepgram verification.

Can run completely offline against `FakeDeepgramServer` (including mid-sentence chaos
socket kills) or stream a local 16 kHz mono WAV/PCM file through the Gateway.

CLI usage (offline self-check with mid-sentence socket drop):
    uv run python -m eval.replay --chaos-drop-ms 1200
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from fastapi.testclient import TestClient
from tests.fixtures.fake_deepgram import (
    FakeDeepgramServer,
    ScriptedChunk,
    ScriptedWord,
    make_stamped_pcm_frame,
)

from anamnesis.domain.enums import Discipline, SessionStatus, SpeakerRole, UserRole
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import Session, User
from anamnesis.gateway.fallback_sink import InMemoryObjectStorage
from anamnesis.main import create_app
from anamnesis.security.crypto import generate_dek


@dataclass(frozen=True, slots=True)
class PersistedSegmentRecord:
    segment_id: UUID
    session_id: UUID
    seq: int
    speaker: int
    role: SpeakerRole
    start_ms: int
    end_ms: int
    text_enc: bytes
    text_redacted: str
    asr_conf: float


@dataclass(frozen=True, slots=True)
class ReplayReport:
    """Structured outcome of a simulated clinical streaming session."""

    total_audio_ms: int
    reconnects: int
    keepalives_sent: int
    final_turns: list[dict[str, Any]]
    interim_count: int
    role_prompts: list[dict[str, Any]]
    stream_events: list[tuple[str, dict[str, str]]]
    persisted_segments: list[PersistedSegmentRecord]


class InMemoryGatewayStore:
    """Fast in-memory implementation of `GatewaySessionStoreProtocol` for replay & tests."""

    def __init__(
        self,
        session: Session,
        keyterms: tuple[str, ...] = ("therex", "dard", "nahi", "chakkar"),
    ) -> None:
        self.session = session
        self.keyterms = keyterms
        self.pauses: list[tuple[int, int | None]] = []
        self.segments: list[PersistedSegmentRecord] = []

    async def load_for_gateway(
        self, session_id: UUID
    ) -> tuple[Session, tuple[str, ...], int] | None:
        if session_id != self.session.id:
            return None
        max_seq = max((s.seq for s in self.segments), default=0)
        return self.session, self.keyterms, max_seq

    async def activate_live(self, session_id: UUID, *, started_at: datetime) -> Session:
        from anamnesis.domain.errors import StateTransitionError

        if self.session.consent_at is None or self.session.payer_id is None:
            raise StateTransitionError("Missing consent or payer")
        self.session = Session(
            id=self.session.id,
            patient_id=self.session.patient_id,
            clinician_id=self.session.clinician_id,
            payer_id=self.session.payer_id,
            code_set_id=self.session.code_set_id,
            discipline=self.session.discipline,
            status=SessionStatus.LIVE,
            speaker_roles=dict(self.session.speaker_roles),
            audio_ms=self.session.audio_ms,
            consent_at=self.session.consent_at,
            started_at=self.session.started_at or started_at,
            dek_wrapped=self.session.dek_wrapped,
        )
        return self.session

    async def pause_live(self, session_id: UUID, *, start_ms: int) -> None:
        self.pauses.append((start_ms, None))

    async def resume_live(self, session_id: UUID, *, end_ms: int) -> None:
        if self.pauses and self.pauses[-1][1] is None:
            s_ms, _ = self.pauses[-1]
            self.pauses[-1] = (s_ms, end_ms)

    async def save_speaker_roles(self, session_id: UUID, roles: dict[str, str]) -> None:
        self.session = Session(
            id=self.session.id,
            patient_id=self.session.patient_id,
            clinician_id=self.session.clinician_id,
            payer_id=self.session.payer_id,
            code_set_id=self.session.code_set_id,
            discipline=self.session.discipline,
            status=self.session.status,
            speaker_roles=dict(roles),
            audio_ms=self.session.audio_ms,
            consent_at=self.session.consent_at,
            started_at=self.session.started_at,
            dek_wrapped=self.session.dek_wrapped,
        )

    async def save_final_segment(
        self,
        *,
        segment_id: UUID,
        session_id: UUID,
        seq: int,
        speaker: int,
        role: SpeakerRole,
        start_ms: int,
        end_ms: int,
        text_enc: bytes,
        text_redacted: str,
        asr_conf: float,
        audio_ms: int,
    ) -> UUID:
        for existing in self.segments:
            if existing.seq == seq:
                return existing.segment_id
        rec = PersistedSegmentRecord(
            segment_id=segment_id,
            session_id=session_id,
            seq=seq,
            speaker=speaker,
            role=role,
            start_ms=start_ms,
            end_ms=end_ms,
            text_enc=text_enc,
            text_redacted=text_redacted,
            asr_conf=asr_conf,
        )
        self.segments.append(rec)
        return segment_id

    async def end_session(self, session_id: UUID, *, audio_ms: int, ended_at: datetime) -> None:
        self.session = Session(
            id=self.session.id,
            patient_id=self.session.patient_id,
            clinician_id=self.session.clinician_id,
            payer_id=self.session.payer_id,
            code_set_id=self.session.code_set_id,
            discipline=self.session.discipline,
            status=SessionStatus.ENDED,
            speaker_roles=dict(self.session.speaker_roles),
            audio_ms=audio_ms,
            consent_at=self.session.consent_at,
            started_at=self.session.started_at,
            ended_at=ended_at,
            dek_wrapped=self.session.dek_wrapped,
        )


class _ReplayRedis:
    def __init__(self) -> None:
        self.stream_events: list[tuple[str, dict[str, str]]] = []

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    async def xadd(
        self,
        name: str,
        fields: dict[str, str],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> str:
        self.stream_events.append((name, dict(fields)))
        return f"{len(self.stream_events)}-0"


class _NoopEngine:
    async def dispose(self) -> None:
        return None


def default_bilingual_script() -> list[ScriptedChunk]:
    """Golden 3-second bilingual PT encounter script (clinician Q + patient Urdu/English A)."""
    return [
        ScriptedChunk(
            trigger_at_ms=500,
            is_final=False,
            words=(
                ScriptedWord("Any", "Any", 100, 250, speaker=0),
                ScriptedWord("numbness", "numbness", 260, 480, speaker=0),
            ),
        ),
        ScriptedChunk(
            trigger_at_ms=1000,
            is_final=True,
            speech_final=True,
            words=(
                ScriptedWord("Any", "Any", 100, 250, speaker=0),
                ScriptedWord("numbness", "numbness", 260, 480, speaker=0),
                ScriptedWord("in", "in", 500, 620, speaker=0),
                ScriptedWord("your", "your", 630, 760, speaker=0),
                ScriptedWord("knee", "knee?", 770, 980, speaker=0),
            ),
        ),
        # Split across 1100..2200ms so a chaos drop at 1200ms hits right mid-sentence!
        ScriptedChunk(
            trigger_at_ms=1500,
            is_final=True,
            speech_final=False,
            words=(
                ScriptedWord("nah", "Nah", 1100, 1250, speaker=1, confidence=0.68),
                ScriptedWord("he", "he,", 1260, 1450, speaker=1, confidence=0.70),
            ),
        ),
        ScriptedChunk(
            trigger_at_ms=2300,
            is_final=True,
            speech_final=True,
            words=(
                ScriptedWord("bas", "bas", 1520, 1700, speaker=1, confidence=0.92),
                ScriptedWord("right", "right", 1720, 1900, speaker=1, confidence=0.97),
                ScriptedWord("ghutnay", "ghutnay", 1920, 2120, speaker=1, confidence=0.89),
                ScriptedWord("dard", "dard.", 2130, 2280, speaker=1, confidence=0.94),
            ),
        ),
    ]


def run_offline_replay(
    *,
    chaos_drop_ms: int | None = 1200,
    total_duration_ms: int = 2600,
) -> ReplayReport:
    """Execute a full end-to-end Gateway WebSocket replay and return structured metrics."""
    fake_dg = FakeDeepgramServer(
        chunks=default_bilingual_script(),
        drop_schedule_ms={0: chaos_drop_ms} if chaos_drop_ms is not None else {},
    )
    fake_redis = _ReplayRedis()
    noop_engine: Any = _NoopEngine()
    app = create_app(
        oltp_engine=noop_engine,
        job_engine=noop_engine,
        redis_client=fake_redis,
    )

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
        cipher = app.state.envelope_cipher
        token_svc = app.state.token_service
        access_token, _ = token_svc.create_access_token(clinician)
        wrapped_dek = cipher.wrap_dek(generate_dek(), session_id=session_id)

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
        gateway_store = InMemoryGatewayStore(sess)
        app.state.gateway_store = gateway_store
        app.state.deepgram_transport_factory = fake_dg.connect
        app.state.fallback_storage = InMemoryObjectStorage()
        app.state.gateway_backoff_schedule_s = (0.01, 0.02)

        final_turns: list[dict[str, Any]] = []
        role_prompts: list[dict[str, Any]] = []
        interim_count = 0
        reconnects = 0
        ended_audio_ms = 0

        with client.websocket_connect(f"/v1/ws/sessions/{session_id}") as ws:
            ws.send_json({"type": "auth", "access_token": access_token, "last_seen_seq": 0})
            ready = ws.receive_json()
            assert ready["type"] == "session.ready"

            for offset_ms in range(0, total_duration_ms, 100):
                ws.send_bytes(make_stamped_pcm_frame(offset_ms, 100))

            ws.send_json({"type": "finalize"})

            while True:
                event = ws.receive_json()
                etype = event["type"]
                if etype == "transcript.interim":
                    interim_count += 1
                elif etype == "transcript.final":
                    final_turns.append(event)
                elif etype == "speaker.role_prompt":
                    role_prompts.append(event)
                elif etype == "session.ended":
                    reconnects = int(event["reconnects"])
                    ended_audio_ms = int(event["audio_ms"])
                    break

    return ReplayReport(
        total_audio_ms=ended_audio_ms,
        reconnects=reconnects,
        keepalives_sent=fake_dg.keepalive_count,
        final_turns=final_turns,
        interim_count=interim_count,
        role_prompts=role_prompts,
        stream_events=fake_redis.stream_events,
        persisted_segments=gateway_store.segments,
    )


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Anamnesis Phase 2 audio replay harness.")
    parser.add_argument(
        "--chaos-drop-ms",
        type=int,
        default=1200,
        help="Inject mid-sentence Deepgram socket drop at N ms (0 to disable).",
    )
    args = parser.parse_args()
    drop_ms = args.chaos_drop_ms if args.chaos_drop_ms > 0 else None
    report = run_offline_replay(chaos_drop_ms=drop_ms)
    print(
        f"Replay complete | audio_ms={report.total_audio_ms} "
        f"| reconnects={report.reconnects} | turns={len(report.final_turns)}"
    )
    for turn in report.final_turns:
        print(
            f"  [seq={turn['seq']} spk={turn['speaker']} ({turn['role']}) "
            f"{turn['start_ms']}..{turn['end_ms']}ms]: {turn['text']} "
            f"(urdu_cues={turn['urdu_cues']})"
        )


if __name__ == "__main__":
    _cli()


__all__ = [
    "InMemoryGatewayStore",
    "PersistedSegmentRecord",
    "ReplayReport",
    "default_bilingual_script",
    "run_offline_replay",
]

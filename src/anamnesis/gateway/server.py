"""Zero-loss WebSocket audio relay gateway (`WS /v1/ws/sessions/{session_id}`).

Security & Streaming Safeguards:
  1. Zero-JWT-in-URL: Any WebSocket request carrying `token` or `access_token` in query
     parameters is rejected immediately with close code `1008` so credentials never
     appear in reverse-proxy or container access logs.
  2. First-Frame JSON Auth: Client must send `{"type": "auth", "access_token": "..."}`
     within `auth_timeout_s` (5.0 s) before any audio frame is accepted.
  3. Monotonic Byte-Counted Clock + 10s Circular Ring Buffer: Never uses `time.time()`
     for transcript offsets; survives mid-sentence Deepgram drops with zero word loss.
  4. Pause KeepAlive: Sends `{"type": "KeepAlive"}` every 5 s while paused so Deepgram
     does not drop the idle upstream socket during a clinical break.
  5. Envelope Encryption + Sharded Redis Stream Handoff: Encrypts raw segment text with
     the session's AES-256-GCM DEK (`aad = session_id || segment_id`), writes a redacted
     placeholder copy via regex firewall until Phase 4 Presidio worker runs, and appends
     to `anamnesis:seg:{session_id.int % shard_count}`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import SecretStr

from anamnesis.config import Settings
from anamnesis.db.repositories import GatewaySessionStoreProtocol, SqlGatewaySessionStore
from anamnesis.domain.enums import UserRole
from anamnesis.domain.errors import AnamnesisError
from anamnesis.domain.ids import new_id
from anamnesis.gateway.deepgram_client import (
    DeepgramStreamingSession,
    DeepgramTransportFactory,
    default_deepgram_transport,
)
from anamnesis.gateway.fallback_sink import (
    EncryptedAudioFallbackSink,
    LocalDirectoryObjectStorage,
    ObjectStorageBackend,
)
from anamnesis.gateway.outbox import SessionOutbox
from anamnesis.gateway.ring_buffer import AudioRingBuffer, MonotonicAudioClock
from anamnesis.gateway.turn_builder import (
    ClinicianRoleGuesser,
    CompletedTurn,
    SpeakerRolePrompt,
    TurnBuilder,
)
from anamnesis.observability.metrics import LIVE_SESSIONS_GAUGE
from anamnesis.security.auth import TokenService
from anamnesis.security.crypto import EnvelopeCipher, generate_dek
from anamnesis.security.phi_logging import scrub_phi_text
from anamnesis.streaming.shards import (
    publish_segment_to_shard,
    publish_speaker_rewind_to_shard,
    pubsub_channel_for_session,
)
from anamnesis.streaming.shards import (
    stream_for_session as stream_for_session,
)

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["gateway"])

WS_POLICY_VIOLATION = 1008
WS_INTERNAL_ERROR = 1011
AUTH_FRAME_TIMEOUT_S = 5.0
KEEPALIVE_INTERVAL_S = 5.0
STREAM_MAXLEN = 20_000


class RedisStreamPublisher(Protocol):
    """Minimal Redis Streams `xadd` contract used by the Gateway."""

    async def xadd(
        self,
        name: str,
        fields: dict[str, str],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> Any: ...


async def _send_ws_json(ws: WebSocket, lock: asyncio.Lock, payload: dict[str, Any]) -> None:
    async with lock:
        await ws.send_text(json.dumps(payload))


@router.websocket("/v1/ws/sessions/{session_id}")
async def session_audio_websocket(websocket: WebSocket, session_id: UUID) -> None:
    """Live clinical visit WebSocket endpoint."""
    # 1. Reject JWT tokens in URL query parameters BEFORE processing
    if "token" in websocket.query_params or "access_token" in websocket.query_params:
        await websocket.accept()
        await websocket.close(
            code=WS_POLICY_VIOLATION,
            reason="Do not pass tokens in URL query params; send first-frame JSON auth",
        )
        return

    await websocket.accept()
    ws_send_lock = asyncio.Lock()

    app_state = websocket.app.state
    settings: Settings = app_state.settings
    token_service: TokenService = app_state.token_service
    cipher: EnvelopeCipher = app_state.envelope_cipher
    store: GatewaySessionStoreProtocol = getattr(app_state, "gateway_store", None) or (
        SqlGatewaySessionStore(app_state.oltp_session_factory)
    )
    redis_pub: RedisStreamPublisher | None = getattr(app_state, "redis", None)
    dg_transport: DeepgramTransportFactory = getattr(
        app_state,
        "deepgram_transport_factory",
        default_deepgram_transport,
    )
    fallback_storage: ObjectStorageBackend = getattr(app_state, "fallback_storage", None) or (
        LocalDirectoryObjectStorage(Path("/tmp/anamnesis-fallback-audio"))  # noqa: S108
    )
    keepalive_interval_s: float = float(
        getattr(app_state, "gateway_keepalive_interval_s", KEEPALIVE_INTERVAL_S)
    )
    backoff_schedule_s: tuple[float, ...] = tuple(
        getattr(app_state, "gateway_backoff_schedule_s", (0.25, 0.5, 1.0, 2.0))
    )
    max_outage_seconds: float = float(getattr(app_state, "gateway_max_outage_seconds", 10.0))

    # 2. First-Frame JSON Auth within 5 seconds
    last_seen_seq = 0
    try:
        raw_auth = await asyncio.wait_for(websocket.receive_text(), timeout=AUTH_FRAME_TIMEOUT_S)
        auth_msg = json.loads(raw_auth)
        if not isinstance(auth_msg, dict) or auth_msg.get("type") != "auth":
            await websocket.close(code=WS_POLICY_VIOLATION, reason="First frame must be auth JSON")
            return
        principal = token_service.decode_access_token(str(auth_msg.get("access_token", "")))
        last_seen_seq = max(0, int(auth_msg.get("last_seen_seq", 0)))
    except (TimeoutError, ValueError, json.JSONDecodeError, AnamnesisError):
        await websocket.close(code=WS_POLICY_VIOLATION, reason="Authentication failed")
        return

    # 3. Load session, verify ownership + consent + payer, unwrap per-session DEK
    loaded = await store.load_for_gateway(session_id)
    if loaded is None:
        await websocket.close(code=WS_POLICY_VIOLATION, reason="Session not found")
        return
    session, keyterms, max_seq = loaded

    if principal.role != UserRole.ADMIN and session.clinician_id != principal.user_id:
        await websocket.close(code=WS_POLICY_VIOLATION, reason="Forbidden for this session")
        return

    try:
        live_session = await store.activate_live(session_id, started_at=datetime.now(UTC))
    except AnamnesisError as exc:
        await websocket.close(code=WS_POLICY_VIOLATION, reason=exc.detail[:120])
        return

    session_dek = (
        cipher.unwrap_dek(live_session.dek_wrapped, session_id=session_id)
        if live_session.dek_wrapped is not None
        else generate_dek()
    )

    clock = MonotonicAudioClock(initial_bytes=live_session.audio_ms * 32)
    ring = AudioRingBuffer(
        capacity_seconds=settings.deepgram.ring_buffer_seconds,
        clock=clock,
    )
    guesser = ClinicianRoleGuesser(initial_mapping=live_session.speaker_roles)
    turn_builder = TurnBuilder(role_guesser=guesser, initial_seq=max_seq)
    fallback_sink = EncryptedAudioFallbackSink(
        storage=fallback_storage,
        session_id=session_id,
        session_dek=session_dek,
    )
    shard_stream = stream_for_session(session_id, settings.redis.shard_count)

    async def _persist_and_emit_turns(
        turns: list[CompletedTurn],
        prompt: SpeakerRolePrompt | None,
    ) -> None:
        for turn in turns:
            seg_id = new_id()
            text_enc = cipher.encrypt_segment_text(
                turn.text,
                dek=session_dek,
                session_id=session_id,
                segment_id=seg_id,
            )
            redacted = scrub_phi_text(turn.text)
            persisted_id = await store.save_final_segment(
                segment_id=seg_id,
                session_id=session_id,
                seq=turn.seq,
                speaker=turn.speaker,
                role=turn.role,
                start_ms=turn.start_ms,
                end_ms=turn.end_ms,
                text_enc=text_enc,
                text_redacted=redacted,
                asr_conf=turn.asr_conf,
                audio_ms=ring.current_ms,
            )
            if redis_pub is not None and hasattr(redis_pub, "xadd"):
                with contextlib.suppress(Exception):
                    await publish_segment_to_shard(
                        redis_pub,
                        session_id=session_id,
                        seq=turn.seq,
                        segment_id=persisted_id,
                        shard_count=settings.redis.shard_count,
                        maxlen=STREAM_MAXLEN,
                    )
            await _send_ws_json(
                websocket,
                ws_send_lock,
                {
                    "type": "transcript.final",
                    "segment_id": str(persisted_id),
                    "seq": turn.seq,
                    "speaker": turn.speaker,
                    "role": turn.role.value,
                    "start_ms": turn.start_ms,
                    "end_ms": turn.end_ms,
                    "text": turn.text,
                    "urdu_cues": list(turn.urdu_cues),
                },
            )

        if prompt is not None:
            await store.save_speaker_roles(session_id, guesser.speaker_roles_json())
            await _send_ws_json(
                websocket,
                ws_send_lock,
                {
                    "type": "speaker.role_prompt",
                    "guessed_clinician_speaker": prompt.guessed_clinician_speaker,
                    "speaker_roles": {
                        str(sp): role.value for sp, role in prompt.speaker_roles.items()
                    },
                    "samples": {str(sp): sample for sp, sample in prompt.sample_utterances.items()},
                },
            )

    async def _on_deepgram_event(message: dict[str, Any], offset_ms: int) -> None:
        interim, completed_turns, role_prompt = turn_builder.handle_deepgram_message(
            message,
            connection_offset_ms=offset_ms,
        )
        if interim is not None:
            await _send_ws_json(
                websocket,
                ws_send_lock,
                {
                    "type": "transcript.interim",
                    "speaker": interim.speaker,
                    "role": interim.role.value,
                    "start_ms": interim.start_ms,
                    "end_ms": interim.end_ms,
                    "text": interim.text,
                },
            )
        if completed_turns or role_prompt is not None:
            await _persist_and_emit_turns(completed_turns, role_prompt)

    async def _on_degraded_change(degraded: bool, reason: str) -> None:
        await _send_ws_json(
            websocket,
            ws_send_lock,
            {"type": "gateway.degraded", "degraded": degraded, "reason": reason},
        )

    dg_override_key: str | None = getattr(app_state, "deepgram_api_key_override", None)
    dg_override_model: str | None = getattr(app_state, "deepgram_model_override", None)
    effective_dg_settings = settings.deepgram.model_copy(
        update={
            **({"api_key": SecretStr(dg_override_key)} if dg_override_key is not None else {}),
            **({"model": dg_override_model} if dg_override_model is not None else {}),
        }
    )

    dg_session = DeepgramStreamingSession(
        settings=effective_dg_settings,
        ring_buffer=ring,
        on_event=_on_deepgram_event,
        watermark_fn=lambda: turn_builder.last_committed_word_end_ms,
        keyterms=keyterms,
        fallback_sink=fallback_sink,
        on_degraded_change=_on_degraded_change,
        transport_factory=dg_transport,
        backoff_schedule_s=backoff_schedule_s,
        max_outage_seconds=max_outage_seconds,
    )

    paused = False
    stop_event = asyncio.Event()
    finalized_cleanly = False

    LIVE_SESSIONS_GAUGE.inc()
    try:
        using_real_dg = dg_transport is default_deepgram_transport
        active_dg_key = effective_dg_settings.api_key.get_secret_value().strip()
        if using_real_dg and (not active_dg_key or active_dg_key == "dev-placeholder-key"):
            await _send_ws_json(
                websocket,
                ws_send_lock,
                {
                    "type": "gateway.degraded",
                    "degraded": True,
                    "reason": "deepgram_api_key_not_configured",
                },
            )
            await websocket.close(
                code=WS_POLICY_VIOLATION,
                reason="Deepgram API key not configured",
            )
            return

        await dg_session.start()
        await _send_ws_json(
            websocket,
            ws_send_lock,
            {
                "type": "session.ready",
                "session_id": str(session_id),
                "audio_ms": ring.current_ms,
                "shard": shard_stream,
            },
        )

        async def _keepalive_loop() -> None:
            while not stop_event.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(stop_event.wait(), timeout=keepalive_interval_s)
                if stop_event.is_set():
                    break
                if paused:
                    await dg_session.send_keepalive()

        async def _pump_outbox_and_pubsub() -> None:
            if redis_pub is None or not hasattr(redis_pub, "zrangebyscore"):
                return
            outbox = SessionOutbox(
                redis_pub,  # type: ignore[arg-type]
                shard_count=settings.redis.shard_count,
                max_events=settings.redis.outbox_max_events,
            )
            highest_seq = last_seen_seq
            pubsub = redis_pub.pubsub() if hasattr(redis_pub, "pubsub") else None
            try:
                if pubsub is not None:
                    await pubsub.subscribe(pubsub_channel_for_session(session_id))

                missed = await outbox.replay_since(session_id, last_seen_seq)
                for item in missed:
                    seq_val = int(item.get("outbox_seq", 0))
                    if seq_val > highest_seq:
                        highest_seq = seq_val
                        await _send_ws_json(websocket, ws_send_lock, item)

                if pubsub is None:
                    return
                while not stop_event.is_set():
                    msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.1)
                    if msg is not None and msg.get("data"):
                        raw_data = msg["data"]
                        decoded = (
                            raw_data.decode("utf-8")
                            if isinstance(raw_data, bytes)
                            else str(raw_data)
                        )
                        envelope = json.loads(decoded)
                        seq_val = int(envelope.get("outbox_seq", 0))
                        if seq_val > highest_seq:
                            highest_seq = seq_val
                            await _send_ws_json(websocket, ws_send_lock, envelope)
                    else:
                        await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("gateway.outbox_pump_stopped", exc_type=type(exc).__name__)
            finally:
                if pubsub is not None:
                    with contextlib.suppress(Exception):
                        await pubsub.unsubscribe(pubsub_channel_for_session(session_id))
                        await pubsub.aclose()

        keepalive_task = asyncio.create_task(_keepalive_loop())
        outbox_task = asyncio.create_task(_pump_outbox_and_pubsub())
        try:
            while not stop_event.is_set():
                ws_msg = await websocket.receive()
                msg_type = ws_msg.get("type")
                if msg_type == "websocket.disconnect":
                    break

                raw_bytes: bytes | None = ws_msg.get("bytes")
                if raw_bytes is not None:
                    if not paused and len(raw_bytes) > 0:
                        frame = ring.append(raw_bytes)
                        await dg_session.send_audio(frame)
                    continue

                raw_text: str | None = ws_msg.get("text")
                if raw_text is not None:
                    ctrl = json.loads(raw_text)
                    action = ctrl.get("type")
                    if action == "pause" and not paused:
                        paused = True
                        await store.pause_live(session_id, start_ms=ring.current_ms)
                        await _send_ws_json(
                            websocket,
                            ws_send_lock,
                            {"type": "session.paused", "at_ms": ring.current_ms},
                        )
                    elif action == "resume" and paused:
                        paused = False
                        await store.resume_live(session_id, end_ms=ring.current_ms)
                        await _send_ws_json(
                            websocket,
                            ws_send_lock,
                            {"type": "session.resumed", "at_ms": ring.current_ms},
                        )
                    elif action == "speaker.confirm":
                        clin_sp = int(ctrl["clinician_speaker"])
                        roles = guesser.confirm_clinician_speaker(clin_sp)
                        await store.save_speaker_roles(session_id, roles)
                        if redis_pub is not None and hasattr(redis_pub, "xadd"):
                            with contextlib.suppress(Exception):
                                await publish_speaker_rewind_to_shard(
                                    redis_pub,
                                    session_id=session_id,
                                    speaker_roles=roles,
                                    shard_count=settings.redis.shard_count,
                                    maxlen=STREAM_MAXLEN,
                                )
                        await _send_ws_json(
                            websocket,
                            ws_send_lock,
                            {"type": "speaker.roles_updated", "speaker_roles": roles},
                        )
                    elif action == "finalize":
                        finalized_cleanly = True
                        stop_event.set()
                        await dg_session.finalize_and_close()
                        flushed_turns, flushed_prompt = turn_builder.flush()
                        if flushed_turns or flushed_prompt is not None:
                            await _persist_and_emit_turns(flushed_turns, flushed_prompt)
                        await store.end_session(
                            session_id,
                            audio_ms=ring.current_ms,
                            ended_at=datetime.now(UTC),
                        )
                        await _send_ws_json(
                            websocket,
                            ws_send_lock,
                            {
                                "type": "session.ended",
                                "audio_ms": ring.current_ms,
                                "reconnects": dg_session.reconnect_count,
                            },
                        )
                        break
        finally:
            stop_event.set()
            keepalive_task.cancel()
            outbox_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await keepalive_task
            with contextlib.suppress(asyncio.CancelledError):
                await outbox_task
    except WebSocketDisconnect:
        pass
    finally:
        if not finalized_cleanly:
            await dg_session.finalize_and_close()
            flushed_turns, flushed_prompt = turn_builder.flush()
            if flushed_turns or flushed_prompt is not None:
                with contextlib.suppress(Exception):
                    await _persist_and_emit_turns(flushed_turns, flushed_prompt)
        LIVE_SESSIONS_GAUGE.dec()
        with contextlib.suppress(Exception):
            await websocket.close()

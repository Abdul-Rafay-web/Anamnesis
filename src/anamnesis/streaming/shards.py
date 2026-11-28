"""Deterministic 16-shard Redis Stream key space and typed event serialization.

Why we shard by `session_id.int % 16` instead of one global worker queue:
  In a clinical dialogue:
    Segment 1 (Clinician): "Any numbness or tingling in your leg?"
    Segment 2 (Patient):   "Nahi."
  If Segment 1 and Segment 2 went into a single multi-worker queue, Worker B could finish
  processing tiny 1-word Segment 2 *before* Worker A finished Segment 1 — so "Nahi" would
  arrive before the question existed!
  Hashing `session_id.int % shard_count` guarantees every event for a given visit lands in
  the exact same shard stream in strict FIFO order, owned by one leased worker at a time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol
from uuid import UUID

from anamnesis.domain.errors import ValidationError
from anamnesis.observability.tracing import get_current_trace_id, get_current_traceparent

DEFAULT_SHARD_COUNT = 16
DEFAULT_STREAM_MAXLEN = 20_000
CONSUMER_GROUP_NAME = "nlp"

StreamEventKind = Literal["segment", "speaker_rewind"]


class RedisStreamWriter(Protocol):
    """Minimal `xadd` contract for publishing onto a sharded Redis Stream."""

    async def xadd(
        self,
        name: str,
        fields: dict[str, str],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> Any: ...


def shard_for_session(session_id: UUID, shard_count: int = DEFAULT_SHARD_COUNT) -> int:
    """Deterministically map a UUIDv7 `session_id` to shard `0 .. shard_count - 1`."""
    if shard_count < 1:
        msg = f"shard_count must be >= 1, got {shard_count}"
        raise ValidationError(msg)
    return session_id.int % shard_count


def stream_key_for_shard(shard: int) -> str:
    return f"anamnesis:seg:{shard}"


def stream_for_session(session_id: UUID, shard_count: int = DEFAULT_SHARD_COUNT) -> str:
    return stream_key_for_shard(shard_for_session(session_id, shard_count))


def lease_key_for_shard(shard: int) -> str:
    return f"anamnesis:lease:{shard}"


def fence_key_for_shard(shard: int) -> str:
    return f"anamnesis:fence:{shard}"


def state_key_for_session(session_id: UUID) -> str:
    return f"anamnesis:state:{session_id}"


def state_fence_key_for_session(session_id: UUID) -> str:
    return f"anamnesis:state_fence:{session_id}"


def outbox_stream_key(session_id: UUID) -> str:
    return f"anamnesis:outbox:{session_id}"


def outbox_seq_key(session_id: UUID) -> str:
    return f"anamnesis:outbox_seq:{session_id}"


def outbox_dedup_key(session_id: UUID) -> str:
    return f"anamnesis:outbox_dedup:{session_id}"


def pubsub_channel_for_session(session_id: UUID) -> str:
    return f"anamnesis:pub:{session_id}"


@dataclass(frozen=True, slots=True)
class ShardStreamEntry:
    """Parsed Redis Stream message consumed by an `nlp_worker`."""

    entry_id: str
    kind: StreamEventKind
    session_id: UUID
    seq: int
    segment_id: UUID | None = None
    speaker_roles: dict[str, str] | None = None
    traceparent: str | None = None


def _decode_str(val: bytes | str) -> str:
    return val.decode("utf-8") if isinstance(val, bytes) else val


def parse_shard_entry(
    raw_entry_id: bytes | str,
    raw_fields: dict[bytes | str, bytes | str],
) -> ShardStreamEntry:
    """Decode a raw `(entry_id, fields)` pair from `XREADGROUP` or `XAUTOCLAIM`."""
    entry_id = _decode_str(raw_entry_id)
    decoded = {_decode_str(k): _decode_str(v) for k, v in raw_fields.items()}
    raw_kind = decoded.get("kind", "segment")
    kind: StreamEventKind = "speaker_rewind" if raw_kind == "speaker_rewind" else "segment"
    session_id = UUID(decoded["session"])
    seq = int(decoded.get("seq", "0"))
    raw_seg_id = decoded.get("segment_id")
    segment_id = UUID(raw_seg_id) if raw_seg_id else None
    raw_roles = decoded.get("speaker_roles")
    speaker_roles = json.loads(raw_roles) if raw_roles else None
    raw_tp = decoded.get("traceparent")
    return ShardStreamEntry(
        entry_id=entry_id,
        kind=kind,
        session_id=session_id,
        seq=seq,
        segment_id=segment_id,
        speaker_roles=speaker_roles,
        traceparent=raw_tp if raw_tp else None,
    )


async def publish_segment_to_shard(
    redis: RedisStreamWriter,
    *,
    session_id: UUID,
    seq: int,
    segment_id: UUID,
    shard_count: int = DEFAULT_SHARD_COUNT,
    maxlen: int = DEFAULT_STREAM_MAXLEN,
    traceparent: str | None = None,
) -> str:
    """Append a finalized transcript segment notification to the session's deterministic shard."""
    fields: dict[str, str] = {
        "kind": "segment",
        "session": str(session_id),
        "seq": str(seq),
        "segment_id": str(segment_id),
    }
    resolved_tp = traceparent or (
        get_current_traceparent() if get_current_trace_id() is not None else None
    )
    if resolved_tp is not None:
        fields["traceparent"] = resolved_tp

    raw_id = await redis.xadd(
        stream_for_session(session_id, shard_count),
        fields,
        maxlen=maxlen,
        approximate=True,
    )
    return _decode_str(raw_id)


async def publish_speaker_rewind_to_shard(
    redis: RedisStreamWriter,
    *,
    session_id: UUID,
    speaker_roles: dict[str, str],
    shard_count: int = DEFAULT_SHARD_COUNT,
    maxlen: int = DEFAULT_STREAM_MAXLEN,
) -> str:
    """Append a clinician speaker-role confirmation so the shard worker rewinds cleanly."""
    raw_id = await redis.xadd(
        stream_for_session(session_id, shard_count),
        {
            "kind": "speaker_rewind",
            "session": str(session_id),
            "seq": "0",
            "speaker_roles": json.dumps(speaker_roles, sort_keys=True),
        },
        maxlen=maxlen,
        approximate=True,
    )
    return _decode_str(raw_id)

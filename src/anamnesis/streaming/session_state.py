"""Fenced rolling 12-segment session state store in Redis (TTL = 6 hours).

Holds per-visit streaming context for `nlp_worker`:
  - Trailing 12 finalized segments (with redacted text & speaker roles for rewind)
  - Pending question buffer, active card scores, and running timed service state
  - Last processed `seq` watermark (idempotency guard during `XAUTOCLAIM` recovery)
  - Monotonic `fence_token` enforced atomically via `COMMIT_FENCED_STATE_LUA`
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol
from uuid import UUID

from anamnesis.domain.enums import SpeakerRole
from anamnesis.streaming.lease import FencingTokenRejectedError
from anamnesis.streaming.shards import (
    DEFAULT_SHARD_COUNT,
    fence_key_for_shard,
    shard_for_session,
    state_fence_key_for_session,
    state_key_for_session,
)

MAX_ROLLING_SEGMENTS = 12
DEFAULT_STATE_TTL_SECONDS = 6 * 3600  # 6 hours

# KEYS[1] = state_key, KEYS[2] = state_fence_key, KEYS[3] = shard_fence_key
# ARGV[1] = incoming_fence, ARGV[2] = payload_json, ARGV[3] = ttl_seconds
COMMIT_FENCED_STATE_LUA = """
local incoming_fence = tonumber(ARGV[1])
local stored_fence = tonumber(redis.call('GET', KEYS[2]) or '0')
local shard_fence = tonumber(redis.call('GET', KEYS[3]) or '0')

if incoming_fence < stored_fence or incoming_fence < shard_fence then
    return 0
end

local ttl = tonumber(ARGV[3])
redis.call('SET', KEYS[2], tostring(incoming_fence), 'EX', ttl)
redis.call('SET', KEYS[1], ARGV[2], 'EX', ttl)
return 1
"""


class StateRedisProtocol(Protocol):
    async def get(self, key: str) -> Any: ...
    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class RollingSegment:
    """Compact PHI-free rolling segment entry retained in the 12-turn worker window."""

    segment_id: str
    seq: int
    speaker: int
    role: str
    start_ms: int
    end_ms: int
    text_redacted: str
    entities: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class SessionStateSnapshot:
    """Immutable snapshot persisted to `anamnesis:state:{session}` after each segment."""

    session_id: str
    last_processed_seq: int = 0
    fence_token: int = 0
    quiet_mode: bool = False
    speaker_roles: dict[str, str] = field(default_factory=dict)
    recent_segments: tuple[RollingSegment, ...] = ()
    pending_questions: list[dict[str, Any]] = field(default_factory=list)
    active_cards: dict[str, dict[str, Any]] = field(default_factory=dict)
    running_services: list[dict[str, Any]] = field(default_factory=list)

    def append_segment(
        self,
        segment: RollingSegment,
        *,
        fence_token: int,
        quiet_mode: bool | None = None,
    ) -> SessionStateSnapshot:
        """Return a new snapshot with `segment` appended and window trimmed to 12 turns."""
        filtered = [s for s in self.recent_segments if s.seq != segment.seq]
        filtered.append(segment)
        filtered.sort(key=lambda s: s.seq)
        trimmed = tuple(filtered[-MAX_ROLLING_SEGMENTS:])
        return SessionStateSnapshot(
            session_id=self.session_id,
            last_processed_seq=max(self.last_processed_seq, segment.seq),
            fence_token=fence_token,
            quiet_mode=self.quiet_mode if quiet_mode is None else quiet_mode,
            speaker_roles=dict(self.speaker_roles),
            recent_segments=trimmed,
            pending_questions=list(self.pending_questions),
            active_cards=dict(self.active_cards),
            running_services=list(self.running_services),
        )

    def with_rewound_speaker_roles(
        self,
        new_roles: dict[str, str],
        *,
        fence_token: int,
    ) -> SessionStateSnapshot:
        """Re-map speaker roles across all 12 rolling turns when clinician taps 'This is me'."""
        rewound = tuple(
            RollingSegment(
                segment_id=seg.segment_id,
                seq=seg.seq,
                speaker=seg.speaker,
                role=new_roles.get(str(seg.speaker), SpeakerRole.UNKNOWN.value),
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                text_redacted=seg.text_redacted,
                entities=list(seg.entities),
            )
            for seg in self.recent_segments
        )
        return SessionStateSnapshot(
            session_id=self.session_id,
            last_processed_seq=self.last_processed_seq,
            fence_token=fence_token,
            quiet_mode=self.quiet_mode,
            speaker_roles=dict(new_roles),
            recent_segments=rewound,
            pending_questions=list(self.pending_questions),
            active_cards=dict(self.active_cards),
            running_services=list(self.running_services),
        )

    def to_json(self) -> str:
        payload = asdict(self)
        payload["recent_segments"] = [asdict(s) for s in self.recent_segments]
        return json.dumps(payload, separators=(",", ":"), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str | bytes) -> SessionStateSnapshot:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        data = json.loads(text)
        segs = tuple(RollingSegment(**item) for item in data.get("recent_segments", []))
        return cls(
            session_id=str(data["session_id"]),
            last_processed_seq=int(data.get("last_processed_seq", 0)),
            fence_token=int(data.get("fence_token", 0)),
            quiet_mode=bool(data.get("quiet_mode", False)),
            speaker_roles=dict(data.get("speaker_roles", {})),
            recent_segments=segs,
            pending_questions=list(data.get("pending_questions", [])),
            active_cards=dict(data.get("active_cards", {})),
            running_services=list(data.get("running_services", [])),
        )


class FencedSessionStateStore:
    """Loads and atomically commits `SessionStateSnapshot` guarded by monotonic fencing."""

    def __init__(
        self,
        redis: StateRedisProtocol,
        *,
        shard_count: int = DEFAULT_SHARD_COUNT,
        ttl_seconds: int = DEFAULT_STATE_TTL_SECONDS,
    ) -> None:
        self._redis = redis
        self._shard_count = shard_count
        self._ttl_seconds = ttl_seconds

    async def load(self, session_id: UUID) -> SessionStateSnapshot:
        raw = await self._redis.get(state_key_for_session(session_id))
        if raw is None:
            return SessionStateSnapshot(session_id=str(session_id))
        return SessionStateSnapshot.from_json(raw)

    async def commit(self, session_id: UUID, snapshot: SessionStateSnapshot) -> None:
        """Atomically persist `snapshot` if `snapshot.fence_token` is not superseded."""
        shard = shard_for_session(session_id, self._shard_count)
        updated = SessionStateSnapshot(
            session_id=str(session_id),
            last_processed_seq=snapshot.last_processed_seq,
            fence_token=snapshot.fence_token,
            quiet_mode=snapshot.quiet_mode,
            speaker_roles=dict(snapshot.speaker_roles),
            recent_segments=snapshot.recent_segments,
            pending_questions=list(snapshot.pending_questions),
            active_cards=dict(snapshot.active_cards),
            running_services=list(snapshot.running_services),
        )
        ok = await self._redis.eval(
            COMMIT_FENCED_STATE_LUA,
            3,
            state_key_for_session(session_id),
            state_fence_key_for_session(session_id),
            fence_key_for_shard(shard),
            str(updated.fence_token),
            updated.to_json(),
            str(self._ttl_seconds),
        )
        if int(ok) != 1:
            msg = (
                f"Rejected stale state commit for session {session_id} "
                f"with superseded fence_token={updated.fence_token}"
            )
            raise FencingTokenRejectedError(msg)

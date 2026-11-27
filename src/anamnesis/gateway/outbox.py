"""Numbered per-session Outbox + Redis Pub/Sub fanout for zero-gap client reconnects.

Why Pub/Sub alone loses clinical cards on clinic Wi-Fi -> LTE handoffs:
  Redis `PUBLISH` is fire-and-forget: if the therapist walks into an elevator and their
  WebSocket disconnects for 3 seconds while the NLP worker emits Card #15, a pure Pub/Sub
  channel drops Card #15 into the void!

How `SessionOutbox` guarantees zero missed and zero duplicated UI events:
  1. Every server-pushed event (`card.proposed`, `billing.preview`, `backpressure.quiet_mode`,
     `speaker.rewound`) is committed via one atomic Redis Lua script (`APPEND_FENCED_OUTBOX_LUA`):
     - Verifies the worker's `fence_token` is not stale (anti-split-brain!).
     - Deduplicates by `dedup_key` so `XAUTOCLAIM` crash recovery never emits duplicate cards!
     - Assigns a monotonic per-session integer `outbox_seq = 1, 2, 3, ...`.
     - Stores the JSON envelope in bounded ZSET `anamnesis:outbox:{session}` (max 500 events,
       6-hour TTL) AND calls `PUBLISH anamnesis:pub:{session}` atomically!
  2. When a mobile client reconnects with `{"type": "auth", ..., "last_seen_seq": 14}`, the
     Gateway subscribes to Pub/Sub first, replays `replay_since(session_id, 14)` (`15, 16, ...`),
     and suppresses any live Pub/Sub packet with `outbox_seq <= highest_delivered_seq`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from anamnesis.streaming.lease import FencingTokenRejectedError
from anamnesis.streaming.shards import (
    DEFAULT_SHARD_COUNT,
    fence_key_for_shard,
    outbox_dedup_key,
    outbox_seq_key,
    outbox_stream_key,
    pubsub_channel_for_session,
    shard_for_session,
    state_fence_key_for_session,
)

DEFAULT_OUTBOX_MAX_EVENTS = 500
DEFAULT_OUTBOX_TTL_SECONDS = 6 * 3600  # 6 hours

# KEYS[1] = outbox_zset_key
# KEYS[2] = outbox_seq_key
# KEYS[3] = outbox_dedup_hash_key
# KEYS[4] = state_fence_key
# KEYS[5] = shard_fence_key
# ARGV[1] = incoming_fence (0 bypasses fence check for non-worker gateway events)
# ARGV[2] = dedup_id ("" disables dedup)
# ARGV[3] = base_json_object
# ARGV[4] = pubsub_channel
# ARGV[5] = max_events
# ARGV[6] = ttl_seconds
APPEND_FENCED_OUTBOX_LUA = """
local incoming_fence = tonumber(ARGV[1])
if incoming_fence > 0 then
    local stored_fence = tonumber(redis.call('GET', KEYS[4]) or '0')
    local shard_fence = tonumber(redis.call('GET', KEYS[5]) or '0')
    if incoming_fence < stored_fence or incoming_fence < shard_fence then
        return {0, 0, ''}
    end
end

local dedup_id = ARGV[2]
if dedup_id ~= '' then
    local existing_seq = redis.call('HGET', KEYS[3], dedup_id)
    if existing_seq then
        local seq_num = tonumber(existing_seq)
        local existing_items = redis.call('ZRANGEBYSCORE', KEYS[1], seq_num, seq_num)
        local payload = existing_items[1] or ''
        return {2, seq_num, payload}
    end
end

local seq = redis.call('INCR', KEYS[2])
local doc = cjson.decode(ARGV[3])
doc['outbox_seq'] = seq
local encoded = cjson.encode(doc)

redis.call('ZADD', KEYS[1], seq, encoded)
local max_events = tonumber(ARGV[5])
local count = redis.call('ZCARD', KEYS[1])
if count > max_events then
    redis.call('ZREMRANGEBYRANK', KEYS[1], 0, count - max_events - 1)
end

if dedup_id ~= '' then
    redis.call('HSET', KEYS[3], dedup_id, tostring(seq))
end

local ttl = tonumber(ARGV[6])
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
redis.call('EXPIRE', KEYS[3], ttl)
redis.call('PUBLISH', ARGV[4], encoded)

return {1, seq, encoded}
"""


class OutboxRedisProtocol(Protocol):
    """Redis subset required by `SessionOutbox`."""

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...
    async def zrangebyscore(self, name: str, min: str | int, max: str | int) -> Any: ...


@dataclass(frozen=True, slots=True)
class OutboxPublishResult:
    """Result of appending an event to a session's numbered outbox."""

    outbox_seq: int
    deduplicated: bool
    envelope: dict[str, Any]


def _decode_str(raw: bytes | str) -> str:
    return raw.decode("utf-8") if isinstance(raw, bytes) else raw


class SessionOutbox:
    """Numbered per-session backlog + atomic Pub/Sub broadcaster."""

    def __init__(
        self,
        redis: OutboxRedisProtocol,
        *,
        shard_count: int = DEFAULT_SHARD_COUNT,
        max_events: int = DEFAULT_OUTBOX_MAX_EVENTS,
        ttl_seconds: int = DEFAULT_OUTBOX_TTL_SECONDS,
    ) -> None:
        self._redis = redis
        self._shard_count = shard_count
        self._max_events = max_events
        self._ttl_seconds = ttl_seconds

    async def publish(
        self,
        session_id: UUID,
        payload: dict[str, Any],
        *,
        fence_token: int = 0,
        dedup_id: str = "",
    ) -> OutboxPublishResult:
        """Atomically assign `outbox_seq`, store in ZSET, and `PUBLISH` to live Gateway."""
        shard = shard_for_session(session_id, self._shard_count)
        base_json = json.dumps(payload, separators=(",", ":"), default=str)
        res = await self._redis.eval(
            APPEND_FENCED_OUTBOX_LUA,
            5,
            outbox_stream_key(session_id),
            outbox_seq_key(session_id),
            outbox_dedup_key(session_id),
            state_fence_key_for_session(session_id),
            fence_key_for_shard(shard),
            str(fence_token),
            dedup_id,
            base_json,
            pubsub_channel_for_session(session_id),
            str(self._max_events),
            str(self._ttl_seconds),
        )
        status_code = int(res[0])
        if status_code == 0:
            msg = (
                f"Rejected stale outbox publish for session {session_id} "
                f"with superseded fence_token={fence_token}"
            )
            raise FencingTokenRejectedError(msg)

        seq = int(res[1])
        encoded_raw = _decode_str(res[2]) if res[2] else ""
        envelope = json.loads(encoded_raw) if encoded_raw else {**payload, "outbox_seq": seq}
        return OutboxPublishResult(
            outbox_seq=seq,
            deduplicated=(status_code == 2),
            envelope=envelope,
        )

    async def replay_since(
        self,
        session_id: UUID,
        last_seen_seq: int,
    ) -> list[dict[str, Any]]:
        """Return all buffered events with `outbox_seq > last_seen_seq` in ascending order."""
        exclusive_min = f"({max(0, last_seen_seq)}"
        raw_items = await self._redis.zrangebyscore(
            outbox_stream_key(session_id),
            exclusive_min,
            "+inf",
        )
        if not raw_items:
            return []
        events = [json.loads(_decode_str(item)) for item in raw_items]
        events.sort(key=lambda e: int(e.get("outbox_seq", 0)))
        return events

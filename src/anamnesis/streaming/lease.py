"""Monotonic fencing-token shard leases via atomic Redis Lua scripts (Safeguard #3).

Why a simple TTL lock (`SET NX PX 15000`) is NOT enough (The Split-Brain Zombie Problem):
  1. Worker A acquires Shard 3 (`SET anamnesis:lease:3 worker-A NX PX 15000`).
  2. Worker A reads Segment 5, then suffers a 16-second OS / GC pause.
  3. At 15.001 s, Redis expires `anamnesis:lease:3`.
  4. Worker B acquires Shard 3, processes Segments 5, 6, 7, and writes new session state.
  5. At 16.0 s, Zombie Worker A wakes up! Thinking it still owns Shard 3, it overwrites
     Redis state with stale Segment 5 data — destroying Segments 6 and 7!

How Monotonic Fencing Tokens make Split-Brain mathematically impossible:
  - Every new lease acquisition atomically increments `INCR anamnesis:fence:{shard}`
    (Worker A gets `fence = 1`; when Worker B takes over, Worker B gets `fence = 2`).
  - Every state write and outbox append checks `incoming_fence >= stored_fence` AND
    `incoming_fence >= current_shard_fence` inside a single-threaded Redis Lua script.
  - When Zombie Worker A (`fence = 1`) wakes up, Redis sees `1 < 2` and rejects the write!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from anamnesis.domain.errors import ConflictError
from anamnesis.streaming.shards import fence_key_for_shard, lease_key_for_shard

# KEYS[1] = lease_key, KEYS[2] = fence_key
# ARGV[1] = worker_id, ARGV[2] = ttl_ms
ACQUIRE_SHARD_LEASE_LUA = """
local current_owner = redis.call('GET', KEYS[1])
if not current_owner then
    redis.call('SET', KEYS[1], ARGV[1], 'PX', tonumber(ARGV[2]))
    local fence = redis.call('INCR', KEYS[2])
    return {1, fence}
end
if current_owner == ARGV[1] then
    redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[2]))
    local fence = tonumber(redis.call('GET', KEYS[2]) or '0')
    if fence == 0 then
        fence = redis.call('INCR', KEYS[2])
    end
    return {1, fence}
end
return {0, 0}
"""

# KEYS[1] = lease_key, KEYS[2] = fence_key
# ARGV[1] = worker_id, ARGV[2] = expected_fence, ARGV[3] = ttl_ms
RENEW_SHARD_LEASE_LUA = """
local current_owner = redis.call('GET', KEYS[1])
local current_fence = tonumber(redis.call('GET', KEYS[2]) or '0')
if current_owner == ARGV[1] and current_fence == tonumber(ARGV[2]) then
    redis.call('PEXPIRE', KEYS[1], tonumber(ARGV[3]))
    return 1
end
return 0
"""

# KEYS[1] = lease_key, KEYS[2] = fence_key
# ARGV[1] = worker_id, ARGV[2] = expected_fence
RELEASE_SHARD_LEASE_LUA = """
local current_owner = redis.call('GET', KEYS[1])
local current_fence = tonumber(redis.call('GET', KEYS[2]) or '0')
if current_owner == ARGV[1] and current_fence == tonumber(ARGV[2]) then
    redis.call('DEL', KEYS[1])
    return 1
end
return 0
"""


class FencingTokenRejectedError(ConflictError):
    """Raised when a stale worker's fencing token has been superseded by a newer owner."""

    error_type = "https://anamnesis.dev/problems/fencing-token-rejected"
    title = "Stale Shard Fencing Token Rejected"


class RedisEvalProtocol(Protocol):
    """Minimal Redis `eval` interface for atomic Lua execution."""

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class ShardLease:
    """Active lease grant pairing a shard ID, worker ID, and monotonic fencing token."""

    shard: int
    worker_id: str
    fence_token: int
    ttl_ms: int


class ShardLeaseManager:
    """Acquires, renews, and releases monotonic fenced shard leases in Redis."""

    def __init__(
        self,
        redis: RedisEvalProtocol,
        *,
        worker_id: str,
        ttl_ms: int = 15_000,
    ) -> None:
        if ttl_ms < 100:
            msg = f"Lease ttl_ms must be >= 100, got {ttl_ms}"
            raise ValueError(msg)
        if not worker_id.strip():
            msg = "worker_id must be non-empty"
            raise ValueError(msg)
        self._redis = redis
        self._worker_id = worker_id
        self._ttl_ms = ttl_ms

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def ttl_ms(self) -> int:
        return self._ttl_ms

    @property
    def heartbeat_interval_s(self) -> float:
        """Renew every 1/3rd of TTL (e.g., every 5.0 s for a 15.0 s lease)."""
        return (self._ttl_ms / 1_000.0) / 3.0

    async def try_acquire(self, shard: int) -> ShardLease | None:
        """Attempt to claim `shard`; returns `ShardLease` with incremented fence or `None`."""
        res = await self._redis.eval(
            ACQUIRE_SHARD_LEASE_LUA,
            2,
            lease_key_for_shard(shard),
            fence_key_for_shard(shard),
            self._worker_id,
            str(self._ttl_ms),
        )
        acquired = int(res[0])
        fence = int(res[1])
        if acquired != 1:
            return None
        return ShardLease(
            shard=shard,
            worker_id=self._worker_id,
            fence_token=fence,
            ttl_ms=self._ttl_ms,
        )

    async def renew(self, lease: ShardLease) -> bool:
        """Extend lease TTL if and only if `worker_id` and `fence_token` still own `shard`."""
        res = await self._redis.eval(
            RENEW_SHARD_LEASE_LUA,
            2,
            lease_key_for_shard(lease.shard),
            fence_key_for_shard(lease.shard),
            self._worker_id,
            str(lease.fence_token),
            str(lease.ttl_ms),
        )
        return int(res) == 1

    async def release(self, lease: ShardLease) -> bool:
        """Voluntarily release `shard` during graceful worker drain."""
        res = await self._redis.eval(
            RELEASE_SHARD_LEASE_LUA,
            2,
            lease_key_for_shard(lease.shard),
            fence_key_for_shard(lease.shard),
            self._worker_id,
            str(lease.fence_token),
        )
        return int(res) == 1

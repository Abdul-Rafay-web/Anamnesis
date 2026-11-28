"""Atomic Redis Lua sliding-window rate limiter (`src/anamnesis/security/rate_limit.py`).

Why Sliding-Window ZSET in Redis Lua beats Fixed-Window `INCR` counters:
  - Fixed-Window Boundary Burst Bug: With a 60-second bucket `12:00:00..12:01:00` allowing
    10 requests, an attacker can send 10 requests at `12:00:59` and 10 more at `12:01:01`
    (20 requests in 2 seconds = 2x limit bypass!).
  - Exact Rolling Window: Our Redis Lua script stores request timestamps in a Sorted Set
    (`ZSET`) per identity key. On every request at `now_ms`, Redis atomically:
      1. Evicts all entries with score `<= now_ms - window_ms` (`ZREMRANGEBYSCORE`).
      2. Counts active entries inside the rolling window (`ZCARD`).
      3. Rejects immediately (`allowed = 0`) if `count >= max_requests`, returning exact
         `retry_after_ms` from the oldest active entry in the window.
      4. Otherwise inserts `(now_ms, unique_member)` (`ZADD`) and sets `PEXPIRE window_ms`.

Approved Phase 8 Policy Thresholds:
  - `/v1/auth/login`: `10 requests / 60,000 ms` per client IP.
  - General REST API: `120 requests / 60,000 ms` per authenticated user / IP.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.db.models import AuditLogORM, SessionORM
from anamnesis.domain.errors import RateLimitExceededError
from anamnesis.domain.ids import new_id
from anamnesis.security.crypto import EnvelopeCipher

AUTH_LOGIN_LIMIT_PER_MIN = 10
GENERAL_API_LIMIT_PER_MIN = 120
DEFAULT_WINDOW_MS = 60_000

SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local max_requests = tonumber(ARGV[3])
local member = ARGV[4]

local cutoff_ms = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff_ms)

local current_count = redis.call('ZCARD', key)
if current_count >= max_requests then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if oldest and #oldest >= 2 then
        local oldest_ms = tonumber(oldest[2])
        retry_ms = math.max(1, (oldest_ms + window_ms) - now_ms)
    end
    return {0, current_count, retry_ms}
end

redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
return {1, current_count + 1, 0}
"""


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Outcome of a single sliding-window rate limit check."""

    allowed: bool
    limit: int
    current_count: int
    remaining: int
    retry_after_ms: int
    window_ms: int


class SlidingWindowRateLimiter:
    """Redis Lua sliding-window rate limiter with deterministic in-process fallback."""

    def __init__(
        self,
        redis: Any | None = None,
        *,
        key_prefix: str = "anamnesis:rl",
    ) -> None:
        self._redis = redis
        self._prefix = key_prefix
        self._local_windows: dict[str, list[int]] = {}

    async def check(
        self,
        bucket: str,
        subject: str,
        *,
        limit: int = GENERAL_API_LIMIT_PER_MIN,
        window_ms: int = DEFAULT_WINDOW_MS,
        now_ms: int | None = None,
    ) -> RateLimitDecision:
        """Atomically evaluate and record a request inside `[now - window, now]`."""
        ts_ms = now_ms if now_ms is not None else (time.monotonic_ns() // 1_000_000)
        full_key = f"{self._prefix}:{bucket}:{subject}"
        member = f"{ts_ms}:{new_id()}"

        if self._redis is not None and hasattr(self._redis, "eval"):
            raw: list[Any] = await self._redis.eval(
                SLIDING_WINDOW_LUA,
                1,
                full_key,
                str(ts_ms),
                str(window_ms),
                str(limit),
                member,
            )
            allowed_flag = int(raw[0]) == 1
            count_val = int(raw[1])
            retry_ms = int(raw[2])
            remaining = max(0, limit - count_val) if allowed_flag else 0
            return RateLimitDecision(
                allowed=allowed_flag,
                limit=limit,
                current_count=count_val,
                remaining=remaining,
                retry_after_ms=retry_ms,
                window_ms=window_ms,
            )

        # Deterministic in-memory fallback when Redis is absent in unit tests
        cutoff = ts_ms - window_ms
        history = [t for t in self._local_windows.get(full_key, []) if t > cutoff]
        if len(history) >= limit:
            oldest_ms = history[0]
            retry_ms = max(1, (oldest_ms + window_ms) - ts_ms)
            self._local_windows[full_key] = history
            return RateLimitDecision(
                allowed=False,
                limit=limit,
                current_count=len(history),
                remaining=0,
                retry_after_ms=retry_ms,
                window_ms=window_ms,
            )

        history.append(ts_ms)
        self._local_windows[full_key] = history
        return RateLimitDecision(
            allowed=True,
            limit=limit,
            current_count=len(history),
            remaining=max(0, limit - len(history)),
            retry_after_ms=0,
            window_ms=window_ms,
        )

    async def enforce(
        self,
        bucket: str,
        subject: str,
        *,
        limit: int = GENERAL_API_LIMIT_PER_MIN,
        window_ms: int = DEFAULT_WINDOW_MS,
        now_ms: int | None = None,
    ) -> RateLimitDecision:
        """Raise `RateLimitExceededError` (HTTP 429) if the rolling window limit is exceeded."""
        decision = await self.check(
            bucket,
            subject,
            limit=limit,
            window_ms=window_ms,
            now_ms=now_ms,
        )
        if not decision.allowed:
            retry_sec = max(1, (decision.retry_after_ms + 999) // 1000)
            msg = (
                f"Rate limit exceeded for '{bucket}' ({decision.limit} requests per "
                f"{decision.window_ms // 1000}s). Retry after {retry_sec}s."
            )
            raise RateLimitExceededError(
                msg,
                extensions={
                    "bucket": bucket,
                    "limit": decision.limit,
                    "retry_after_ms": decision.retry_after_ms,
                    "retry_after_seconds": retry_sec,
                },
            )
        return decision


@dataclass(frozen=True, slots=True)
class KekRotationReport:
    """Audit summary of rotating the Master KEK across persisted session DEKs."""

    rotated_session_count: int
    rotated_session_ids: tuple[UUID, ...]
    segments_reencrypted: int  # Always 0! Envelope encryption never touches segments.text_enc


async def rotate_master_kek_across_sessions(
    db: AsyncSession,
    *,
    old_cipher: EnvelopeCipher,
    new_cipher: EnvelopeCipher,
) -> KekRotationReport:
    """Re-wrap every session's 256-bit DEK under `new_cipher` with ZERO segment re-encryption."""
    rows = (
        await db.execute(
            select(SessionORM.id, SessionORM.dek_wrapped).where(SessionORM.dek_wrapped.is_not(None))
        )
    ).all()

    rotated_ids: list[UUID] = []
    for sess_id, wrapped_bytes in rows:
        if wrapped_bytes is None:
            continue
        rewrapped = old_cipher.rewrap_dek(
            bytes(wrapped_bytes),
            session_id=sess_id,
            new_cipher=new_cipher,
        )
        await db.execute(
            update(SessionORM).where(SessionORM.id == sess_id).values(dek_wrapped=rewrapped)
        )
        rotated_ids.append(sess_id)

    from sqlalchemy import insert

    await db.execute(
        insert(AuditLogORM).values(
            actor_id=None,
            action="security.master_kek_rotated",
            entity_type="system",
            entity_id=None,
            payload={
                "rotated_session_count": len(rotated_ids),
                "segments_reencrypted": 0,
            },
            request_id=None,
        )
    )
    await db.flush()

    return KekRotationReport(
        rotated_session_count=len(rotated_ids),
        rotated_session_ids=tuple(rotated_ids),
        segments_reencrypted=0,
    )

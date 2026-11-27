"""Async Redis connection pool factory and readiness probe."""

from __future__ import annotations

import time
from collections.abc import Awaitable
from typing import Protocol, runtime_checkable

from redis.asyncio import Redis
from redis.exceptions import RedisError

from anamnesis.config import Settings
from anamnesis.observability.metrics import READINESS_CHECK_DURATION_SECONDS


@runtime_checkable
class AsyncRedisLike(Protocol):
    """Minimal protocol enabling zero-I/O test doubles alongside real Redis clients."""

    def ping(self) -> Awaitable[bool | str]: ...

    def aclose(self) -> Awaitable[object]: ...


def create_redis_client(settings: Settings) -> Redis:
    """Create a pooled async Redis client configured with bounded socket timeouts."""
    client: Redis = Redis.from_url(
        str(settings.redis.url),
        decode_responses=True,
        max_connections=settings.redis.max_connections,
        socket_timeout=settings.redis.socket_timeout_s,
        socket_connect_timeout=settings.redis.socket_timeout_s,
        health_check_interval=30,
    )
    return client


async def check_redis_ready(client: AsyncRedisLike) -> bool:
    """Verify Redis responds to PING within the caller's deadline."""
    started = time.perf_counter()
    outcome = "error"
    try:
        pong = await client.ping()
        ok = bool(pong)
        outcome = "ok" if ok else "unhealthy"
        return ok
    except (RedisError, OSError, TimeoutError):
        return False
    finally:
        READINESS_CHECK_DURATION_SECONDS.labels(
            dependency="redis",
            outcome=outcome,
        ).observe(time.perf_counter() - started)

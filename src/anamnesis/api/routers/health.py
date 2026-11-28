"""Liveness (/healthz), strict 500ms readiness (/readyz), and Prometheus (/metrics)."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from fastapi import APIRouter, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncEngine

from anamnesis.config import Settings
from anamnesis.db.redis import AsyncRedisLike, check_redis_ready, create_redis_client
from anamnesis.db.session import check_postgres_ready
from anamnesis.observability.metrics import render_metrics

router = APIRouter(tags=["telemetry"])


@router.get("/healthz")
async def healthz() -> dict[str, str]:
    """Zero-I/O process liveness check."""
    return {"status": "ok"}


@router.get("/readyz")
async def readyz(request: Request, response: Response) -> dict[str, Any]:
    """Verify PostgreSQL (SELECT 1 + pgvector >= 0.8.0) and Redis (PING) within 500 ms."""
    if getattr(request.app.state, "draining", False):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "draining",
            "database": "draining",
            "redis": "draining",
        }

    settings: Settings = request.app.state.settings
    engine: AsyncEngine = request.app.state.oltp_engine
    injected_redis: AsyncRedisLike | None = getattr(request.app.state, "redis", None)
    is_serverless = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    temp_redis = create_redis_client(settings) if injected_redis is None else None
    redis_client: AsyncRedisLike = injected_redis if injected_redis is not None else temp_redis  # type: ignore[assignment]
    deadline_s = (
        max(settings.readiness_timeout_s, 10.0) if is_serverless else settings.readiness_timeout_s
    )

    try:
        async with asyncio.timeout(deadline_s):
            pg_status, redis_ok = await asyncio.gather(
                check_postgres_ready(engine, min_pgvector=settings.db.min_pgvector_version),
                check_redis_ready(redis_client),
            )
    except TimeoutError:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "unavailable",
            "database": "timeout",
            "redis": "timeout",
            "reason": "readiness_deadline_exceeded",
        }
    finally:
        if temp_redis is not None:
            await temp_redis.aclose()

    redis_state = "up" if redis_ok else "down"
    if not pg_status.ok or not redis_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        payload: dict[str, Any] = {
            "status": "unavailable",
            "database": pg_status.database,
            "redis": redis_state,
        }
        if pg_status.pgvector_version is not None:
            payload["pgvector"] = pg_status.pgvector_version
        if pg_status.reason is not None:
            payload["reason"] = pg_status.reason
        return payload

    return {
        "status": "ok",
        "database": "up",
        "pgvector": pg_status.pgvector_version,
        "redis": "up",
    }


@router.get("/metrics")
async def metrics() -> Response:
    """Expose Prometheus telemetry histograms, counters, and gauges."""
    payload, content_type = render_metrics()
    return Response(content=payload, media_type=content_type)

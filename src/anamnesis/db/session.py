"""Dual SQLAlchemy async engines (live OLTP vs batch jobs) and Postgres readiness."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

from sqlalchemy import event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.pool import NullPool

from anamnesis.config import Settings
from anamnesis.observability.context import get_request_id, sanitize_correlation_id
from anamnesis.observability.metrics import READINESS_CHECK_DURATION_SECONDS

_VERSION_DIGITS_RE = re.compile(r"(\d+)")


@dataclass(frozen=True, slots=True)
class PostgresReadiness:
    """Structured result of a PostgreSQL + pgvector readiness probe."""

    ok: bool
    database: LiteralStatus
    pgvector_version: str | None = None
    reason: str | None = None


LiteralStatus = str


def parse_version_tuple(raw: str) -> tuple[int, int, int]:
    """Parse an extension version string like '0.8.1' into a comparable 3-tuple."""
    parts = [int(m) for m in _VERSION_DIGITS_RE.findall(raw)[:3]]
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _inject_request_id_comment(
    _conn: Any,
    _cursor: Any,
    statement: str,
    parameters: Any,
    _context: Any,
    _executemany: bool,
) -> tuple[str, Any]:
    """Prepend sanitized /* request_id=... */ SQL comment for pg_stat_activity tracing."""
    req_id = get_request_id()
    if req_id is not None:
        safe_id = sanitize_correlation_id(req_id)
        statement = f"/* request_id={safe_id} */ {statement}"
    return statement, parameters


def _attach_query_commenter(engine: AsyncEngine) -> AsyncEngine:
    event.listen(
        engine.sync_engine,
        "before_cursor_execute",
        _inject_request_id_comment,
        retval=True,
    )
    return engine


def create_oltp_engine(settings: Settings) -> AsyncEngine:
    """Create the bounded, strict-timeout async engine for live clinical OLTP paths."""
    timeout_ms = settings.db.oltp_statement_timeout_ms
    is_serverless = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    pool_kwargs: dict[str, Any] = (
        {"poolclass": NullPool}
        if is_serverless
        else {
            "pool_size": settings.db.oltp_pool_size,
            "max_overflow": settings.db.oltp_max_overflow,
            "pool_pre_ping": True,
        }
    )
    cmd_timeout_s = 12.0 if is_serverless else timeout_ms / 1000.0
    stmt_timeout_ms = max(timeout_ms, 10000) if is_serverless else timeout_ms
    engine = create_async_engine(
        str(settings.db.oltp_url),
        **pool_kwargs,
        connect_args={
            "timeout": cmd_timeout_s,
            "command_timeout": cmd_timeout_s,
            "server_settings": {
                "statement_timeout": str(stmt_timeout_ms),
                "application_name": "anamnesis-oltp",
            },
        },
    )
    return _attach_query_commenter(engine)


def create_job_engine(settings: Settings) -> AsyncEngine:
    """Create the isolated async engine for offline batch & arq worker queries."""
    timeout_ms = settings.db.job_statement_timeout_ms
    is_serverless = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    pool_kwargs: dict[str, Any] = (
        {"poolclass": NullPool}
        if is_serverless
        else {
            "pool_size": settings.db.job_pool_size,
            "max_overflow": settings.db.job_max_overflow,
            "pool_pre_ping": True,
        }
    )
    engine = create_async_engine(
        str(settings.db.job_url),
        **pool_kwargs,
        connect_args={
            "command_timeout": timeout_ms / 1000.0,
            "server_settings": {
                "statement_timeout": str(timeout_ms),
                "application_name": "anamnesis-jobs",
            },
        },
    )
    return _attach_query_commenter(engine)


# Alias retained for ergonomic imports
create_engine = create_oltp_engine


async def check_postgres_ready(
    engine: AsyncEngine,
    *,
    min_pgvector: tuple[int, int, int] = (0, 8, 0),
) -> PostgresReadiness:
    """Verify PostgreSQL connectivity and pgvector >= min_pgvector in one round-trip."""
    started = time.perf_counter()
    outcome = "error"
    try:
        async with engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT 1 AS alive, "
                    "(SELECT extversion FROM pg_extension WHERE extname = 'vector') AS pgvector_ver"
                )
            )
            row = result.one()
            ext_ver_raw: str | None = row[1]
            if ext_ver_raw is None:
                outcome = "missing_extension"
                return PostgresReadiness(
                    ok=False,
                    database="degraded",
                    pgvector_version=None,
                    reason="pgvector_extension_missing",
                )
            parsed = parse_version_tuple(ext_ver_raw)
            if parsed < min_pgvector:
                outcome = "outdated_extension"
                min_str = ".".join(str(x) for x in min_pgvector)
                return PostgresReadiness(
                    ok=False,
                    database="degraded",
                    pgvector_version=ext_ver_raw,
                    reason=f"pgvector_below_{min_str}",
                )
            outcome = "ok"
            return PostgresReadiness(
                ok=True,
                database="up",
                pgvector_version=ext_ver_raw,
            )
    except (SQLAlchemyError, OSError, TimeoutError):
        return PostgresReadiness(ok=False, database="down", reason="connection_failed")
    finally:
        READINESS_CHECK_DURATION_SECONDS.labels(
            dependency="postgres",
            outcome=outcome,
        ).observe(time.perf_counter() - started)

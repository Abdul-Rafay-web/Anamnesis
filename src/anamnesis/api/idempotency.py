"""Redis-backed Idempotency-Key guard preventing duplicate mutations on flaky clinic Wi-Fi.

Protocol:
  1. Client sends `Idempotency-Key: <uuid-or-opaque-token>` on mutating endpoints.
  2. Server computes `body_hash = SHA-256(canonical JSON payload)`.
  3. Server atomically claims `anamnesis:idemp:{scope}:{key}` via `SET NX EX 60` with
     `{"state": "in_flight", "body_hash": ...}`.
  4. If the key already exists:
     - If `body_hash` differs -> `409 IdempotencyConflictError` (prevents key misuse).
     - If `state == "in_flight"` -> `409 IdempotencyConflictError` (concurrent retry).
     - If `state == "completed"` -> replay the exact stored `(status_code, body)`!
  5. On handler success, overwrite key with `{"state": "completed", ...}` for 24h (`EX 86400`).
  6. On handler failure, delete the `in_flight` key so the client can safely retry.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from anamnesis.domain.errors import IdempotencyConflictError, ValidationError

_MAX_KEY_LENGTH = 128
_IN_FLIGHT_TTL_SECONDS = 60
_COMPLETED_TTL_SECONDS = 86_400


class AsyncKVStore(Protocol):
    """Minimal Redis command subset required by IdempotencyStore."""

    async def get(self, key: str) -> Any: ...

    async def set(
        self,
        key: str,
        value: str,
        *,
        ex: int | None = None,
        nx: bool = False,
    ) -> Any: ...

    async def delete(self, *keys: str) -> Any: ...


@dataclass(frozen=True, slots=True)
class IdempotentResult:
    """Result of an idempotent operation, indicating whether it was replayed."""

    status_code: int
    body: dict[str, Any]
    replayed: bool


def fingerprint_payload(payload: dict[str, Any]) -> str:
    """Return deterministic SHA-256 hex fingerprint of a JSON-serializable payload."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_key(raw_key: str) -> str:
    cleaned = raw_key.strip()
    if not cleaned or len(cleaned) > _MAX_KEY_LENGTH:
        msg = f"Idempotency-Key must be 1..{_MAX_KEY_LENGTH} characters"
        raise ValidationError(msg)
    return cleaned


class IdempotencyGuard:
    """Executes mutating operations at-most-once per (scope, Idempotency-Key)."""

    def __init__(
        self,
        redis: AsyncKVStore,
        *,
        in_flight_ttl_s: int = _IN_FLIGHT_TTL_SECONDS,
        completed_ttl_s: int = _COMPLETED_TTL_SECONDS,
    ) -> None:
        self._redis = redis
        self._in_flight_ttl_s = in_flight_ttl_s
        self._completed_ttl_s = completed_ttl_s

    async def execute(
        self,
        *,
        scope: str,
        idempotency_key: str | None,
        payload: dict[str, Any],
        operation: Callable[[], Awaitable[tuple[int, dict[str, Any]]]],
    ) -> IdempotentResult:
        """Run `operation` once for the given key or replay its cached response."""
        if idempotency_key is None:
            status_code, body = await operation()
            return IdempotentResult(status_code=status_code, body=body, replayed=False)

        key = _validate_key(idempotency_key)
        redis_key = f"anamnesis:idemp:{scope}:{key}"
        body_hash = fingerprint_payload(payload)
        in_flight_record = json.dumps({"state": "in_flight", "body_hash": body_hash})

        claimed = await self._redis.set(
            redis_key,
            in_flight_record,
            ex=self._in_flight_ttl_s,
            nx=True,
        )
        if not claimed:
            existing_raw = await self._redis.get(redis_key)
            if existing_raw is None:
                # Key expired between SET NX and GET; retry claim once
                claimed = await self._redis.set(
                    redis_key,
                    in_flight_record,
                    ex=self._in_flight_ttl_s,
                    nx=True,
                )
                if not claimed:
                    msg = "Concurrent request with the same Idempotency-Key is already in progress"
                    raise IdempotencyConflictError(msg)
            else:
                decoded = (
                    existing_raw.decode("utf-8")
                    if isinstance(existing_raw, bytes)
                    else str(existing_raw)
                )
                record = json.loads(decoded)
                if record.get("body_hash") != body_hash:
                    msg = "Idempotency-Key was already used with a different request payload"
                    raise IdempotencyConflictError(msg)
                if record.get("state") != "completed":
                    msg = "A request with this Idempotency-Key is currently in progress"
                    raise IdempotencyConflictError(msg)
                return IdempotentResult(
                    status_code=int(record["status_code"]),
                    body=dict(record["body"]),
                    replayed=True,
                )

        try:
            status_code, body = await operation()
        except Exception:
            await self._redis.delete(redis_key)
            raise

        completed_record = json.dumps(
            {
                "state": "completed",
                "body_hash": body_hash,
                "status_code": status_code,
                "body": body,
            },
            default=str,
        )
        await self._redis.set(redis_key, completed_record, ex=self._completed_ttl_s)
        return IdempotentResult(status_code=status_code, body=body, replayed=False)

"""Unit tests for Redis-backed Idempotency-Key guard."""

from __future__ import annotations

from typing import Any

import pytest

from anamnesis.api.idempotency import IdempotencyGuard
from anamnesis.domain.errors import IdempotencyConflictError


class _FakeKV:
    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.data.get(key)

    async def set(
        self,
        key: str,
        value: str,
        *,
        ex: int | None = None,
        nx: bool = False,
    ) -> bool:
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.data:
                del self.data[key]
                removed += 1
        return removed


async def test_idempotency_replays_exact_response_without_reexecuting() -> None:
    kv = _FakeKV()
    guard = IdempotencyGuard(kv)
    calls = 0

    async def _op() -> tuple[int, dict[str, Any]]:
        nonlocal calls
        calls += 1
        return 201, {"id": "sess-1", "calls": calls}

    first = await guard.execute(
        scope="POST:/v1/sessions:u1",
        idempotency_key="req-abc-123",
        payload={"patient_id": "p1"},
        operation=_op,
    )
    second = await guard.execute(
        scope="POST:/v1/sessions:u1",
        idempotency_key="req-abc-123",
        payload={"patient_id": "p1"},
        operation=_op,
    )

    assert calls == 1
    assert first.replayed is False
    assert second.replayed is True
    assert second.status_code == 201
    assert second.body == first.body


async def test_idempotency_rejects_different_payload_with_409() -> None:
    kv = _FakeKV()
    guard = IdempotencyGuard(kv)

    async def _op() -> tuple[int, dict[str, Any]]:
        return 201, {"id": "sess-1"}

    await guard.execute(
        scope="POST:/v1/sessions:u1",
        idempotency_key="req-same-key",
        payload={"patient_id": "p1"},
        operation=_op,
    )

    with pytest.raises(IdempotencyConflictError):
        await guard.execute(
            scope="POST:/v1/sessions:u1",
            idempotency_key="req-same-key",
            payload={"patient_id": "p2-different"},
            operation=_op,
        )


async def test_idempotency_releases_lock_on_operation_failure() -> None:
    kv = _FakeKV()
    guard = IdempotencyGuard(kv)

    async def _failing() -> tuple[int, dict[str, Any]]:
        raise RuntimeError("transient db error")

    with pytest.raises(RuntimeError):
        await guard.execute(
            scope="POST:/v1/sessions:u1",
            idempotency_key="req-retry",
            payload={"a": 1},
            operation=_failing,
        )

    async def _succeeding() -> tuple[int, dict[str, Any]]:
        return 201, {"ok": True}

    recovered = await guard.execute(
        scope="POST:/v1/sessions:u1",
        idempotency_key="req-retry",
        payload={"a": 1},
        operation=_succeeding,
    )
    assert recovered.replayed is False
    assert recovered.status_code == 201

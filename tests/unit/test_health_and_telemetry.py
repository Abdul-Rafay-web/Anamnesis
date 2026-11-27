"""Zero-I/O unit tests for /healthz, strict 500ms /readyz, X-Request-ID, and /metrics."""

from __future__ import annotations

import asyncio
import unittest
from typing import Any

try:
    from fastapi.testclient import TestClient

    from anamnesis.config import Settings
    from anamnesis.main import create_app

    _HAS_FASTAPI = True
except ModuleNotFoundError:
    _HAS_FASTAPI = False


class _FakeResult:
    def __init__(self, pgvector_version: str | None) -> None:
        self._row = (1, pgvector_version)

    def one(self) -> tuple[int, str | None]:
        return self._row


class _FakeConn:
    def __init__(self, pgvector_version: str | None, delay_s: float = 0.0) -> None:
        self._pgvector_version = pgvector_version
        self._delay_s = delay_s

    async def __aenter__(self) -> _FakeConn:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    async def execute(self, _stmt: Any) -> _FakeResult:
        return _FakeResult(self._pgvector_version)


class _FakeEngine:
    def __init__(self, pgvector_version: str | None = "0.8.1", delay_s: float = 0.0) -> None:
        self._pgvector_version = pgvector_version
        self._delay_s = delay_s

    def connect(self) -> _FakeConn:
        return _FakeConn(self._pgvector_version, self._delay_s)

    async def dispose(self) -> None:
        return None


class _FakeRedis:
    def __init__(self, ok: bool = True, delay_s: float = 0.0) -> None:
        self._ok = ok
        self._delay_s = delay_s

    async def ping(self) -> bool:
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        return self._ok

    async def aclose(self) -> None:
        return None


def _test_settings(timeout_s: float = 0.2) -> Any:
    return Settings(
        _env_file=None,
        env="test",
        log_json=False,
        readiness_timeout_s=timeout_s,
    )


@unittest.skipUnless(_HAS_FASTAPI, "Requires uv sync (fastapi) installed")
class TestHealthAndTelemetry(unittest.TestCase):
    def test_healthz_echoes_request_id(self) -> None:
        app = create_app(
            settings=_test_settings(),
            oltp_engine=_FakeEngine(),  # type: ignore[arg-type]
            job_engine=_FakeEngine(),  # type: ignore[arg-type]
            redis_client=_FakeRedis(),
        )
        with TestClient(app) as client:
            response = client.get("/healthz", headers={"X-Request-ID": "trace-001"})
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
        assert response.headers["x-request-id"] == "trace-001"

    def test_readyz_passes_when_pgvector_0_8_and_redis_up(self) -> None:
        app = create_app(
            settings=_test_settings(),
            oltp_engine=_FakeEngine(pgvector_version="0.8.1"),  # type: ignore[arg-type]
            job_engine=_FakeEngine(),  # type: ignore[arg-type]
            redis_client=_FakeRedis(ok=True),
        )
        with TestClient(app) as client:
            response = client.get("/readyz")
        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "database": "up",
            "pgvector": "0.8.1",
            "redis": "up",
        }

    def test_readyz_rejects_outdated_pgvector_below_0_8(self) -> None:
        app = create_app(
            settings=_test_settings(),
            oltp_engine=_FakeEngine(pgvector_version="0.7.4"),  # type: ignore[arg-type]
            job_engine=_FakeEngine(),  # type: ignore[arg-type]
            redis_client=_FakeRedis(ok=True),
        )
        with TestClient(app) as client:
            response = client.get("/readyz")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "unavailable"
        assert body["reason"] == "pgvector_below_0.8.0"

    def test_readyz_enforces_strict_timeout_budget(self) -> None:
        app = create_app(
            settings=_test_settings(timeout_s=0.06),
            oltp_engine=_FakeEngine(delay_s=0.25),  # type: ignore[arg-type]
            job_engine=_FakeEngine(),  # type: ignore[arg-type]
            redis_client=_FakeRedis(ok=True),
        )
        with TestClient(app) as client:
            response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json()["reason"] == "readiness_deadline_exceeded"

    def test_metrics_endpoint_exposes_prometheus_histograms(self) -> None:
        app = create_app(
            settings=_test_settings(),
            oltp_engine=_FakeEngine(),  # type: ignore[arg-type]
            job_engine=_FakeEngine(),  # type: ignore[arg-type]
            redis_client=_FakeRedis(),
        )
        with TestClient(app) as client:
            client.get("/healthz")
            metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "anamnesis_http_request_duration_seconds" in metrics_resp.text


if __name__ == "__main__":
    unittest.main()

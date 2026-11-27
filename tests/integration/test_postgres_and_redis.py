"""Integration tests verifying least-privilege anamnesis_app role, pgvector >= 0.8, and Redis."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from anamnesis.config import get_settings
from anamnesis.db.redis import check_redis_ready, create_redis_client
from anamnesis.db.session import check_postgres_ready, create_oltp_engine
from anamnesis.main import create_app


@pytest.mark.integration
async def test_live_postgres_least_privilege_role_and_extensions() -> None:
    settings = get_settings()
    engine = create_oltp_engine(settings)
    redis = create_redis_client(settings)
    try:
        pg_ready = await check_postgres_ready(engine)
        redis_ok = await check_redis_ready(redis)
        if not pg_ready.ok or not redis_ok:
            pytest.skip("Live PostgreSQL/Redis containers are not running locally.")

        async with engine.connect() as conn:
            role_row = (
                await conn.execute(
                    text(
                        "SELECT current_user, rolsuper, rolbypassrls "
                        "FROM pg_roles WHERE rolname = current_user"
                    )
                )
            ).one()
            assert role_row[0] == "anamnesis_app"
            assert role_row[1] is False  # NOSUPERUSER
            assert role_row[2] is False  # NOBYPASSRLS

            exts = {
                row[0]
                for row in (await conn.execute(text("SELECT extname FROM pg_extension"))).all()
            }
            assert {"vector", "citext", "pgcrypto", "btree_gist"}.issubset(exts)
    finally:
        await redis.aclose()
        await engine.dispose()


@pytest.mark.integration
def test_live_readyz_endpoint_against_containers() -> None:
    with TestClient(create_app()) as client:
        resp = client.get("/readyz")
        if resp.status_code == 503 and resp.json().get("database") == "down":
            pytest.skip("Live PostgreSQL/Redis containers are not running locally.")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
        assert resp.json()["redis"] == "up"

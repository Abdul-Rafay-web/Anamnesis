"""Unit tests for correlation contextvars and nested immutable settings."""

from __future__ import annotations

import unittest

from anamnesis.observability.context import (
    bind_correlation_context,
    get_actor_id,
    get_request_id,
    get_session_id,
    sanitize_correlation_id,
)

try:
    from pydantic import ValidationError

    from anamnesis.config import Settings

    _HAS_PYDANTIC = True
except ModuleNotFoundError:
    _HAS_PYDANTIC = False


class TestCorrelationAndSettings(unittest.TestCase):
    def test_contextvars_bind_and_reset_cleanly(self) -> None:
        assert get_request_id() is None
        with bind_correlation_context(
            request_id="req-abc-123",
            session_id="sess-001",
            actor_id="user-42",
        ):
            assert get_request_id() == "req-abc-123"
            assert get_session_id() == "sess-001"
            assert get_actor_id() == "user-42"

            with bind_correlation_context(request_id="req-nested-999"):
                assert get_request_id() == "req-nested-999"
                assert get_session_id() == "sess-001"

            assert get_request_id() == "req-abc-123"

        assert get_request_id() is None
        assert get_session_id() is None
        assert get_actor_id() is None

    def test_unsafe_sql_comment_characters_rejected_and_replaced(self) -> None:
        injected = "123 */ DROP TABLE users; /*"
        safe = sanitize_correlation_id(injected)
        assert "*/" not in safe
        assert "DROP" not in safe
        assert len(safe) == 36

    @unittest.skipUnless(_HAS_PYDANTIC, "Requires pydantic-settings synced via `uv sync`")
    def test_nested_immutable_pydantic_settings(self) -> None:
        dsn = "postgresql+asyncpg://anamnesis_app:pw@localhost:5432/anamnesis"
        settings = Settings(
            _env_file=None,
            database_url=dsn,
            db_pool_size=12,
        )
        assert settings.db.oltp_pool_size == 12
        assert settings.db.oltp_statement_timeout_ms == 2000
        assert settings.emit.stability_hold_ms == 800
        assert settings.emit.show_threshold == 0.60

        with self.assertRaises(ValidationError):
            settings.env = "prod"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()

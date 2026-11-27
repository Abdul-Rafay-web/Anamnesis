"""Async-safe correlation context propagated across tasks, logs, and SQL comments."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from anamnesis.domain.ids import new_id

# Allow only safe ASCII token characters so request IDs can never inject SQL comments or newlines
_SAFE_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

_request_id_var: ContextVar[str | None] = ContextVar("anamnesis_request_id", default=None)
_session_id_var: ContextVar[str | None] = ContextVar("anamnesis_session_id", default=None)
_actor_id_var: ContextVar[str | None] = ContextVar("anamnesis_actor_id", default=None)


def sanitize_correlation_id(raw: str | None) -> str:
    """Validate an incoming X-Request-ID header or mint a fresh UUIDv7 string."""
    if raw is not None:
        candidate = raw.strip()
        if _SAFE_CORRELATION_ID_RE.fullmatch(candidate):
            return candidate
    return str(new_id())


def get_request_id() -> str | None:
    """Return the active request correlation ID for the current async task, if set."""
    return _request_id_var.get()


def get_session_id() -> str | None:
    """Return the active clinical session ID for the current async task, if set."""
    return _session_id_var.get()


def get_actor_id() -> str | None:
    """Return the active authenticated user ID for the current async task, if set."""
    return _actor_id_var.get()


@contextmanager
def bind_correlation_context(
    *,
    request_id: str | None = None,
    session_id: str | None = None,
    actor_id: str | None = None,
) -> Iterator[None]:
    """Bind correlation identifiers for the duration of a synchronous or async block."""
    tokens = []
    if request_id is not None:
        tokens.append((_request_id_var, _request_id_var.set(sanitize_correlation_id(request_id))))
    if session_id is not None:
        tokens.append((_session_id_var, _session_id_var.set(sanitize_correlation_id(session_id))))
    if actor_id is not None:
        tokens.append((_actor_id_var, _actor_id_var.set(sanitize_correlation_id(actor_id))))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)

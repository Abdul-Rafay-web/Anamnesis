"""Typed domain exception hierarchy mapped cleanly to RFC 9457 Problem Details."""

from __future__ import annotations

from typing import Any


class AnamnesisError(Exception):
    """Base error for all Anamnesis domain and application failures."""

    status_code: int = 500
    error_type: str = "https://anamnesis.dev/problems/internal-error"
    title: str = "Internal Server Error"

    def __init__(
        self,
        detail: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        title: str | None = None,
        extensions: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        if status_code is not None:
            self.status_code = status_code
        if error_type is not None:
            self.error_type = error_type
        if title is not None:
            self.title = title
        self.extensions: dict[str, Any] = dict(extensions or {})


class ValidationError(AnamnesisError):
    """Domain invariant or input payload validation failure (HTTP 422)."""

    status_code = 422
    error_type = "https://anamnesis.dev/problems/validation-error"
    title = "Validation Error"


class UnauthorizedError(AnamnesisError):
    """Missing, expired, invalid, or revoked authentication credential (HTTP 401)."""

    status_code = 401
    error_type = "https://anamnesis.dev/problems/unauthorized"
    title = "Unauthorized"


class ForbiddenError(AnamnesisError):
    """Authenticated principal lacks permission for the target action (HTTP 403)."""

    status_code = 403
    error_type = "https://anamnesis.dev/problems/forbidden"
    title = "Forbidden"


class NotFoundError(AnamnesisError):
    """Requested domain entity does not exist (HTTP 404)."""

    status_code = 404
    error_type = "https://anamnesis.dev/problems/not-found"
    title = "Resource Not Found"


class ConflictError(AnamnesisError):
    """Unique constraint, concurrency lock, or business conflict (HTTP 409)."""

    status_code = 409
    error_type = "https://anamnesis.dev/problems/conflict"
    title = "Conflict"


class StateTransitionError(ConflictError):
    """Disallowed session, card, or service lifecycle state transition (HTTP 409)."""

    error_type = "https://anamnesis.dev/problems/invalid-state-transition"
    title = "Invalid State Transition"


class IdempotencyConflictError(ConflictError):
    """Idempotency-Key reused with a different request body or still in flight (HTTP 409)."""

    error_type = "https://anamnesis.dev/problems/idempotency-conflict"
    title = "Idempotency Conflict"


class RateLimitExceededError(AnamnesisError):
    """Sliding-window rate limit exceeded (HTTP 429 Too Many Requests)."""

    status_code = 429
    error_type = "https://anamnesis.dev/problems/rate-limit-exceeded"
    title = "Too Many Requests"

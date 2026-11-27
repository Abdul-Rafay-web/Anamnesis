"""RFC 9457 Problem Details (application/problem+json) FastAPI exception handlers."""

from __future__ import annotations

from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from anamnesis.domain.errors import AnamnesisError
from anamnesis.observability.context import get_request_id

logger = structlog.get_logger(__name__)

PROBLEM_MEDIA_TYPE = "application/problem+json"


def build_problem_response(
    *,
    status_code: int,
    error_type: str,
    title: str,
    detail: str,
    instance: str,
    extensions: dict[str, Any] | None = None,
) -> JSONResponse:
    """Build a standards-compliant RFC 9457 Problem Details JSONResponse."""
    body: dict[str, Any] = {
        "type": error_type,
        "title": title,
        "status": status_code,
        "detail": detail,
        "instance": instance,
    }
    request_id = get_request_id()
    if request_id is not None:
        body["request_id"] = request_id
    if extensions:
        body.update(extensions)
    return JSONResponse(status_code=status_code, content=body, media_type=PROBLEM_MEDIA_TYPE)


def register_problem_handlers(app: FastAPI) -> None:
    """Attach RFC 9457 exception handlers to the FastAPI application."""

    @app.exception_handler(AnamnesisError)
    async def _handle_domain_error(request: Request, exc: AnamnesisError) -> JSONResponse:
        return build_problem_response(
            status_code=exc.status_code,
            error_type=exc.error_type,
            title=exc.title,
            detail=exc.detail,
            instance=request.url.path,
            extensions=exc.extensions,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # Expose only structural field locations and error types (never raw PHI input values)
        safe_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": str(err.get("msg", "Invalid value")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return build_problem_response(
            status_code=422,
            error_type="https://anamnesis.dev/problems/validation-error",
            title="Request Validation Failed",
            detail="One or more request fields failed validation.",
            instance=request.url.path,
            extensions={"errors": safe_errors},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("anamnesis.unhandled_exception", exc_type=type(exc).__name__)
        return build_problem_response(
            status_code=500,
            error_type="https://anamnesis.dev/problems/internal-error",
            title="Internal Server Error",
            detail="An unexpected internal error occurred.",
            instance=request.url.path,
        )

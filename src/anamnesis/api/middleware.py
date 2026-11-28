"""Pure ASGI middleware propagating X-Request-ID and recording Prometheus latency."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

from anamnesis.observability.context import bind_correlation_context, sanitize_correlation_id
from anamnesis.observability.metrics import HTTP_REQUEST_DURATION_SECONDS
from anamnesis.observability.tracing import trace_span

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]


def _extract_header(headers: list[tuple[bytes, bytes]], target_lower: bytes) -> str | None:
    for name, raw_val in headers:
        if name.lower() == target_lower:
            try:
                return raw_val.decode("latin-1")
            except UnicodeDecodeError:
                return None
    return None


def _resolve_route_label(scope: Scope) -> str:
    route = scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str):
        return route_path
    return "unmatched"


class RequestContextMiddleware:
    """Zero-buffering ASGI middleware for correlation IDs and HTTP histograms."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        request_id = sanitize_correlation_id(_extract_header(raw_headers, b"x-request-id"))
        incoming_tp = _extract_header(raw_headers, b"traceparent")
        method = str(scope.get("method") or "UNKNOWN")
        status_code_holder = [500]
        started = time.perf_counter()

        with (
            bind_correlation_context(request_id=request_id),
            trace_span(
                f"http.{method.lower()}",
                incoming_traceparent=incoming_tp,
                attributes={"request_id": request_id, "method": method},
            ) as active_span,
        ):

            async def send_with_request_id(message: dict[str, Any]) -> None:
                if message.get("type") == "http.response.start":
                    status_code_holder[0] = int(message.get("status", 200))
                    out_headers = list(message.get("headers") or [])
                    out_headers.append((b"x-request-id", request_id.encode("ascii")))
                    out_headers.append((b"traceparent", active_span.traceparent.encode("ascii")))
                    message = {**message, "headers": out_headers}
                await send(message)

            try:
                await self.app(scope, receive, send_with_request_id)
            finally:
                elapsed = time.perf_counter() - started
                route_label = _resolve_route_label(scope)
                HTTP_REQUEST_DURATION_SECONDS.labels(
                    method=method,
                    route=route_label,
                    status_code=str(status_code_holder[0]),
                ).observe(elapsed)


class VercelRewritePathMiddleware:
    """Restore original request paths rewritten to /api/index?__vpath=... on Vercel."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") == "http":
            raw_qs = bytes(scope.get("query_string") or b"").decode("latin-1")
            restored_path: str | None = None
            cleaned_qs_bytes: bytes | None = None

            if "__vpath=" in raw_qs:
                pairs = parse_qsl(raw_qs, keep_blank_values=True)
                kept: list[tuple[str, str]] = []
                for key, val in pairs:
                    if key == "__vpath":
                        restored_path = "/" + val.lstrip("/")
                    else:
                        kept.append((key, val))
                cleaned_qs_bytes = urlencode(kept, doseq=True).encode("latin-1")
            elif scope.get("path") in {"/api/index", "/api/index.py"}:
                raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
                for hdr in (b"x-forwarded-uri", b"x-original-url", b"x-matched-path"):
                    candidate = _extract_header(raw_headers, hdr)
                    if candidate and not candidate.startswith("/api/index"):
                        parsed = urlsplit(candidate)
                        restored_path = "/" + parsed.path.lstrip("/")
                        break

            if restored_path is not None:
                updated_scope = {
                    **scope,
                    "path": restored_path,
                    "raw_path": restored_path.encode("utf-8"),
                }
                if cleaned_qs_bytes is not None:
                    updated_scope["query_string"] = cleaned_qs_bytes
                scope = updated_scope

        await self.app(scope, receive, send)

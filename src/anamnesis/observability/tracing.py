"""W3C Trace Context (`traceparent`) distributed tracing across WebSocket, Redis Streams, NLP, & DB.

Implements Phase 8 End-to-End Distributed Tracing (`src/anamnesis/observability/tracing.py`):
  - Parses and formats standard W3C Trace Context headers:
      `00-{32-hex-trace-id}-{16-hex-span-id}-{01}`
  - Propagates `trace_id` and `parent_span_id` across async `ContextVar` boundaries AND
    across Redis Stream shard messages (`traceparent` field in `anamnesis:seg:{shard}`)
    so a single spoken sentence can be traced seamlessly from:
      `gateway.ws_turn -> redis.stream.publish -> nlp_worker.process_segment -> postgres.commit`
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

_W3C_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")

_active_trace_id_var: ContextVar[str | None] = ContextVar("anamnesis_trace_id", default=None)
_active_span_id_var: ContextVar[str | None] = ContextVar("anamnesis_span_id", default=None)


def new_trace_id() -> str:
    """Generate a 128-bit (32 lowercase hex char) W3C trace ID."""
    raw = os.urandom(16).hex()
    return raw if raw != ("0" * 32) else "01" + ("0" * 30)


def new_span_id() -> str:
    """Generate a 64-bit (16 lowercase hex char) W3C span ID."""
    raw = os.urandom(8).hex()
    return raw if raw != ("0" * 16) else "01" + ("0" * 14)


def format_traceparent(trace_id: str, span_id: str, *, sampled: bool = True) -> str:
    """Format a W3C `traceparent` header value (`00-{trace_id}-{span_id}-{flags}`)."""
    flags = "01" if sampled else "00"
    return f"00-{trace_id}-{span_id}-{flags}"


def parse_traceparent(header: str | None) -> tuple[str, str, bool] | None:
    """Parse a W3C `traceparent` string into `(trace_id, parent_span_id, sampled)` or `None`."""
    if not header:
        return None
    m = _W3C_TRACEPARENT_RE.fullmatch(header.strip().lower())
    if m is None:
        return None
    trace_id, span_id, flags = m.group(1), m.group(2), m.group(3)
    if trace_id == ("0" * 32) or span_id == ("0" * 16):
        return None
    sampled = (int(flags, 16) & 1) == 1
    return trace_id, span_id, sampled


def get_current_trace_id() -> str | None:
    return _active_trace_id_var.get()


def get_current_span_id() -> str | None:
    return _active_span_id_var.get()


def get_current_traceparent() -> str:
    """Return active W3C `traceparent` or mint a fresh root context."""
    t_id = _active_trace_id_var.get() or new_trace_id()
    s_id = _active_span_id_var.get() or new_span_id()
    return format_traceparent(t_id, s_id)


@dataclass(frozen=True, slots=True)
class TraceSpanRecord:
    """Completed distributed trace span exported for OpenTelemetry / Grafana Tempo."""

    name: str
    trace_id: str
    span_id: str
    parent_span_id: str | None
    start_ns: int
    end_ns: int
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def traceparent(self) -> str:
        return format_traceparent(self.trace_id, self.span_id)


class InMemorySpanRecorder:
    """Bounded ring buffer of recent completed trace spans for tests & diagnostics."""

    def __init__(self, max_spans: int = 5_000) -> None:
        self._max_spans = max_spans
        self._spans: list[TraceSpanRecord] = []

    def record(self, span: TraceSpanRecord) -> None:
        if len(self._spans) >= self._max_spans:
            self._spans.pop(0)
        self._spans.append(span)

    def spans(self) -> tuple[TraceSpanRecord, ...]:
        return tuple(self._spans)

    def spans_for_trace(self, trace_id: str) -> tuple[TraceSpanRecord, ...]:
        return tuple(s for s in self._spans if s.trace_id == trace_id)

    def clear(self) -> None:
        self._spans.clear()


DEFAULT_SPAN_RECORDER = InMemorySpanRecorder()


@contextmanager
def trace_span(
    name: str,
    *,
    incoming_traceparent: str | None = None,
    attributes: dict[str, Any] | None = None,
    recorder: InMemorySpanRecorder = DEFAULT_SPAN_RECORDER,
) -> Iterator[TraceSpanRecord]:
    """Start a root or child W3C distributed trace span and record its duration on exit."""
    parsed = parse_traceparent(incoming_traceparent)
    parent_span_id: str | None = None
    if parsed is not None:
        trace_id, parent_span_id, _ = parsed
    else:
        existing_trace = _active_trace_id_var.get()
        if existing_trace is not None:
            trace_id = existing_trace
            parent_span_id = _active_span_id_var.get()
        else:
            trace_id = new_trace_id()
            parent_span_id = None

    span_id = new_span_id()
    t_tok = _active_trace_id_var.set(trace_id)
    s_tok = _active_span_id_var.set(span_id)
    start_ns = time.time_ns()
    start_perf = time.perf_counter()
    attrs = dict(attributes or {})

    placeholder = TraceSpanRecord(
        name=name,
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent_span_id,
        start_ns=start_ns,
        end_ns=start_ns,
        duration_ms=0.0,
        attributes=attrs,
    )
    try:
        yield placeholder
    finally:
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000.0, 4)
        end_ns = time.time_ns()
        completed = TraceSpanRecord(
            name=name,
            trace_id=trace_id,
            span_id=span_id,
            parent_span_id=parent_span_id,
            start_ns=start_ns,
            end_ns=end_ns,
            duration_ms=elapsed_ms,
            attributes=attrs,
        )
        recorder.record(completed)
        _active_span_id_var.reset(s_tok)
        _active_trace_id_var.reset(t_tok)

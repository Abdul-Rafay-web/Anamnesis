"""Prometheus telemetry metrics for HTTP, DB, streaming shards, and live NLP SLAs."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client import REGISTRY as DEFAULT_REGISTRY

HTTP_REQUEST_DURATION_SECONDS = Histogram(
    "anamnesis_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    labelnames=("method", "route", "status_code"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

READINESS_CHECK_DURATION_SECONDS = Histogram(
    "anamnesis_readiness_check_duration_seconds",
    "Readiness probe check latency per backing dependency in seconds.",
    labelnames=("dependency", "outcome"),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5),
)

TIME_TO_CARD_SECONDS = Histogram(
    "anamnesis_time_to_card_seconds",
    "End-to-end latency from supporting speech turn end to clinician card visibility.",
    buckets=(0.25, 0.5, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0),
)

NLP_STEP_SECONDS = Histogram(
    "anamnesis_nlp_step_seconds",
    "Per-stage NLP execution latency in seconds.",
    labelnames=("step",),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5),
)

LIVE_SESSIONS_GAUGE = Gauge(
    "anamnesis_live_sessions",
    "Number of active live WebSocket clinical sessions.",
)

SHARD_LAG_GAUGE = Gauge(
    "anamnesis_shard_lag",
    "Pending unacknowledged entries on each Redis Stream shard.",
    labelnames=("shard",),
)

DEEPGRAM_RECONNECTS_TOTAL = Counter(
    "anamnesis_deepgram_reconnects_total",
    "Total Deepgram WebSocket reconnections triggered during live visits.",
)

CARDS_TOTAL = Counter(
    "anamnesis_cards_total",
    "Total clinical suggestion cards by lifecycle action.",
    labelnames=("action",),
)

DECISION_SECONDS = Histogram(
    "anamnesis_decision_seconds",
    "Seconds elapsed between card display and clinician tap.",
    buckets=(0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 45.0, 120.0),
)


def render_metrics(registry: CollectorRegistry = DEFAULT_REGISTRY) -> tuple[bytes, str]:
    """Serialize Prometheus metrics payload and content-type header."""
    return generate_latest(registry), CONTENT_TYPE_LATEST

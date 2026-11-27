"""Standalone `nlp_worker` process entrypoint with SIGTERM drain and OS thread pinning.

Run two workers locally to test live shard balancing and `kill -9` failover:
    uv run python -m anamnesis.streaming.worker --worker-id worker-1
    uv run python -m anamnesis.streaming.worker --worker-id worker-2
"""

from __future__ import annotations

import argparse
import asyncio
import os
import signal
import socket
from typing import Any

import structlog
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.config import Settings, get_settings
from anamnesis.db.redis import create_redis_client
from anamnesis.db.session import create_oltp_engine
from anamnesis.gateway.outbox import SessionOutbox
from anamnesis.nlp.link import ConceptLinker, TwoTierEmbeddingCache
from anamnesis.nlp.pipeline import FastClinicalNlpProcessor, SqlEntityPersistence
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.nlp.retrieve import PostgresHybridRetriever
from anamnesis.observability.logging import configure_logging
from anamnesis.security.crypto import EnvelopeCipher
from anamnesis.streaming.consumer import (
    NlpWorkerSupervisor,
    ShardConsumer,
    SqlSegmentHydrator,
)
from anamnesis.streaming.executor import InferenceExecutor, pin_native_thread_limits
from anamnesis.streaming.lease import ShardLeaseManager
from anamnesis.streaming.session_state import FencedSessionStateStore

logger = structlog.get_logger(__name__)


async def run_nlp_worker(
    *,
    worker_id: str,
    settings: Settings | None = None,
) -> None:
    """Boot and run a leased sharded `nlp_worker` until SIGTERM/SIGINT."""
    pin_native_thread_limits(overwrite=True)
    cfg = settings or get_settings()
    configure_logging(level=cfg.log_level, json_output=cfg.log_json)

    engine = create_oltp_engine(cfg)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    redis_client: Any = create_redis_client(cfg)
    executor = InferenceExecutor(max_workers=2)

    lease_mgr = ShardLeaseManager(
        redis_client,
        worker_id=worker_id,
        ttl_ms=cfg.redis.lease_ttl_ms,
    )
    state_store = FencedSessionStateStore(
        redis_client,
        shard_count=cfg.redis.shard_count,
    )
    outbox = SessionOutbox(
        redis_client,
        shard_count=cfg.redis.shard_count,
        max_events=cfg.redis.outbox_max_events,
    )
    cipher = EnvelopeCipher.from_base64(cfg.security.master_kek_b64.get_secret_value())
    redactor = SessionPhiRedactor(redis=redis_client)
    emb_cache = TwoTierEmbeddingCache(redis=redis_client)
    linker = ConceptLinker(cache=emb_cache)
    retriever = PostgresHybridRetriever(session_factory)
    nlp_processor = FastClinicalNlpProcessor(
        executor,
        redactor=redactor,
        persistence=SqlEntityPersistence(session_factory, cipher),
        linker=linker,
        retriever=retriever,
        emit_settings=cfg.emit,
        pending_timeout_ms=cfg.emit.pending_timeout_ms,
        max_pending_turns=cfg.emit.max_pending_turns,
    )
    consumer = ShardConsumer(
        redis=redis_client,
        state_store=state_store,
        outbox=outbox,
        hydrator=SqlSegmentHydrator(session_factory),
        processor=nlp_processor,
        min_claim_idle_ms=cfg.redis.lease_ttl_ms,
        backpressure_lag_threshold=cfg.emit.backpressure_lag_threshold,
    )
    supervisor = NlpWorkerSupervisor(
        lease_manager=lease_mgr,
        consumer=consumer,
        shard_count=cfg.redis.shard_count,
    )

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, supervisor.stop)

    logger.info(
        "nlp_worker.started",
        worker_id=worker_id,
        pid=os.getpid(),
        shards=cfg.redis.shard_count,
        lease_ttl_ms=cfg.redis.lease_ttl_ms,
    )
    try:
        await supervisor.run_until_stopped()
    finally:
        executor.shutdown(wait=True)
        await redis_client.aclose()
        await engine.dispose()
        logger.info("nlp_worker.stopped", worker_id=worker_id)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Run Anamnesis sharded NLP worker.")
    default_id = f"{socket.gethostname()}-{os.getpid()}"
    parser.add_argument("--worker-id", default=default_id, help="Unique worker identifier.")
    args = parser.parse_args()
    asyncio.run(run_nlp_worker(worker_id=str(args.worker_id)))


if __name__ == "__main__":
    _cli()

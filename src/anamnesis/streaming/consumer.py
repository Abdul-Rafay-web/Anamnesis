"""Sharded Redis Streams consumer, `XAUTOCLAIM` recovery, rewind, and backpressure.

Core distributed guarantees (Phase 3):
  1. Strict Per-Session Causal Order: Every event for `session_id` lives in one shard
     (`session_id.int % 16`), owned by a single leased worker (`ShardLease`).
  2. Crash Recovery (`XAUTOCLAIM`): When a worker takes over a shard after a predecessor
     died (`SIGKILL` / OOM), it first drains unacknowledged entries from the consumer
     group's Pending Entries List (PEL) before reading fresh `>` entries.
  3. Durable-Before-Ack Ordering: `XACK` is called STRICTLY AFTER fenced state snapshot
     (`FencedSessionStateStore`) and fenced `SessionOutbox` writes succeed.
  4. `XPENDING > 200` Quiet-Mode Backpressure: Monitors shard lag and flips `quiet_mode`
     when pending entries exceed `backpressure_lag_threshold` (default 200).
  5. Speaker-Role Rewind: On `speaker_rewind` stream events, updates speaker roles across
     the 12-turn rolling window and reprocesses them off the event loop.
"""

from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

import structlog
from redis.exceptions import ResponseError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.db.models import SegmentORM
from anamnesis.gateway.outbox import SessionOutbox
from anamnesis.observability.metrics import SHARD_LAG_GAUGE
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.lease import (
    FencingTokenRejectedError,
    ShardLease,
    ShardLeaseManager,
)
from anamnesis.streaming.session_state import (
    FencedSessionStateStore,
    RollingSegment,
    SessionStateSnapshot,
)
from anamnesis.streaming.shards import (
    CONSUMER_GROUP_NAME,
    DEFAULT_SHARD_COUNT,
    ShardStreamEntry,
    parse_shard_entry,
    stream_key_for_shard,
)

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class HydratedSegment:
    """PHI-redacted segment record fetched by `nlp_worker` for pipeline execution."""

    segment_id: UUID
    session_id: UUID
    seq: int
    speaker: int
    role: str
    start_ms: int
    end_ms: int
    text_redacted: str


@dataclass(frozen=True, slots=True)
class ProcessorOutput:
    """Output produced by the NLP pipeline for a single segment or rewind pass."""

    updated_state: SessionStateSnapshot
    outbox_events: tuple[tuple[str, dict[str, Any]], ...] = ()


class SegmentHydratorProtocol(Protocol):
    """Loads persisted segment metadata by `(session_id, segment_id)`."""

    async def get_segment(self, session_id: UUID, segment_id: UUID) -> HydratedSegment | None: ...


class SqlSegmentHydrator:
    """PostgreSQL segment loader reading from the OLTP/worker pool."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._factory = session_factory

    async def get_segment(self, session_id: UUID, segment_id: UUID) -> HydratedSegment | None:
        async with self._factory() as db:
            row = (
                await db.execute(
                    select(SegmentORM).where(
                        SegmentORM.id == segment_id,
                        SegmentORM.session_id == session_id,
                    )
                )
            ).scalar_one_or_none()
            if row is None:
                return None
            return HydratedSegment(
                segment_id=row.id,
                session_id=row.session_id,
                seq=row.seq,
                speaker=row.speaker,
                role=row.role.value,
                start_ms=row.start_ms,
                end_ms=row.end_ms,
                text_redacted=row.text_redacted,
            )


class SegmentProcessorProtocol(Protocol):
    """Pluggable NLP processor invoked off the event loop (expanded in Phases 4-6)."""

    async def process_segment(
        self,
        segment: HydratedSegment,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
        quiet_mode: bool,
    ) -> ProcessorOutput: ...

    async def reprocess_rewound_window(
        self,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
    ) -> ProcessorOutput: ...


class Phase3PassthroughProcessor:
    """Default Phase 3 processor running rolling-window updates on `InferenceExecutor`."""

    def __init__(self, executor: InferenceExecutor) -> None:
        self._executor = executor

    @staticmethod
    def _cpu_append(
        segment: HydratedSegment,
        state: SessionStateSnapshot,
        fence_token: int,
        quiet_mode: bool,
    ) -> ProcessorOutput:
        effective_role = state.speaker_roles.get(str(segment.speaker), segment.role)
        rolling = RollingSegment(
            segment_id=str(segment.segment_id),
            seq=segment.seq,
            speaker=segment.speaker,
            role=effective_role,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            text_redacted=segment.text_redacted,
        )
        next_state = state.append_segment(
            rolling,
            fence_token=fence_token,
            quiet_mode=quiet_mode,
        )
        events: list[tuple[str, dict[str, Any]]] = []
        if not quiet_mode:
            events.append(
                (
                    f"seg_ack:{segment.seq}",
                    {
                        "type": "nlp.segment_processed",
                        "seq": segment.seq,
                        "segment_id": str(segment.segment_id),
                        "role": effective_role,
                    },
                )
            )
        return ProcessorOutput(updated_state=next_state, outbox_events=tuple(events))

    @staticmethod
    def _cpu_rewind(state: SessionStateSnapshot, fence_token: int) -> ProcessorOutput:
        dedup = f"rewind:{state.last_processed_seq}:{sorted(state.speaker_roles.items())}"
        event = (
            dedup,
            {
                "type": "speaker.window_reprocessed",
                "rewound_turns": len(state.recent_segments),
                "speaker_roles": dict(state.speaker_roles),
            },
        )
        return ProcessorOutput(updated_state=state, outbox_events=(event,))

    async def process_segment(
        self,
        segment: HydratedSegment,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
        quiet_mode: bool,
    ) -> ProcessorOutput:
        return await self._executor.run_cpu(
            self._cpu_append, segment, state, fence_token, quiet_mode
        )

    async def reprocess_rewound_window(
        self,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
    ) -> ProcessorOutput:
        return await self._executor.run_cpu(self._cpu_rewind, state, fence_token)


class StreamConsumerRedisProtocol(Protocol):
    """Redis Streams + Lua + ZSET interface used by `ShardConsumer`."""

    async def xgroup_create(
        self, name: str, groupname: str, id: str = "0", mkstream: bool = False
    ) -> Any: ...
    async def xpending(self, name: str, groupname: str) -> Any: ...
    async def xautoclaim(
        self,
        name: str,
        groupname: str,
        consumername: str,
        min_idle_time: int,
        start_id: str = "0-0",
        count: int | None = None,
    ) -> Any: ...
    async def xreadgroup(
        self,
        groupname: str,
        consumername: str,
        streams: dict[str, str],
        count: int | None = None,
        block: int | None = None,
    ) -> Any: ...
    async def xack(self, name: str, groupname: str, *ids: str) -> Any: ...
    async def get(self, key: str) -> Any: ...
    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...
    async def zrangebyscore(self, name: str, min: str | int, max: str | int) -> Any: ...


class ShardConsumer:
    """Processes one Redis Stream shard under an active monotonic `ShardLease`."""

    def __init__(
        self,
        *,
        redis: StreamConsumerRedisProtocol,
        state_store: FencedSessionStateStore,
        outbox: SessionOutbox,
        hydrator: SegmentHydratorProtocol,
        processor: SegmentProcessorProtocol,
        group_name: str = CONSUMER_GROUP_NAME,
        batch_size: int = 32,
        block_ms: int = 250,
        min_claim_idle_ms: int = 15_000,
        backpressure_lag_threshold: int = 200,
    ) -> None:
        self._redis = redis
        self._state_store = state_store
        self._outbox = outbox
        self._hydrator = hydrator
        self._processor = processor
        self._group = group_name
        self._batch_size = batch_size
        self._block_ms = block_ms
        self._min_claim_idle_ms = min_claim_idle_ms
        self._lag_threshold = backpressure_lag_threshold

    async def ensure_group(self, shard: int) -> None:
        """Idempotently create consumer group `nlp` and backing stream if absent."""
        stream_key = stream_key_for_shard(shard)
        try:
            await self._redis.xgroup_create(stream_key, self._group, id="0", mkstream=True)
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def inspect_lag(self, shard: int) -> tuple[int, bool]:
        """Return `(pending_pel_count, quiet_mode_active)` and update Prometheus gauge."""
        stream_key = stream_key_for_shard(shard)
        summary = await self._redis.xpending(stream_key, self._group)
        pending = int(summary["pending"]) if isinstance(summary, dict) else int(summary[0])
        SHARD_LAG_GAUGE.labels(shard=str(shard)).set(pending)
        return pending, pending > self._lag_threshold

    async def reclaim_pending(self, lease: ShardLease) -> int:
        """Rescue unacked PEL entries abandoned by a dead worker via `XAUTOCLAIM`."""
        await self.ensure_group(lease.shard)
        stream_key = stream_key_for_shard(lease.shard)
        cursor = "0-0"
        reclaimed_total = 0

        while True:
            res = await self._redis.xautoclaim(
                stream_key,
                self._group,
                lease.worker_id,
                self._min_claim_idle_ms,
                start_id=cursor,
                count=self._batch_size,
            )
            next_cursor_raw = res[0]
            next_cursor = (
                next_cursor_raw.decode("utf-8")
                if isinstance(next_cursor_raw, bytes)
                else str(next_cursor_raw)
            )
            raw_entries = res[1] or []
            if not raw_entries:
                break

            _, quiet_mode = await self.inspect_lag(lease.shard)
            for raw_id, raw_fields in raw_entries:
                if raw_fields is None:
                    # Deleted stream entry still listed in PEL; ack to clean up
                    entry_id_str = (
                        raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
                    )
                    await self._redis.xack(stream_key, self._group, entry_id_str)
                    continue
                parsed = parse_shard_entry(raw_id, raw_fields)
                await self._handle_and_ack(lease, parsed, quiet_mode=quiet_mode)
                reclaimed_total += 1

            if next_cursor in {"0-0", "0"}:
                break
            cursor = next_cursor

        return reclaimed_total

    async def poll_once(self, lease: ShardLease) -> int:
        """Read and process up to `batch_size` fresh entries on `lease.shard`."""
        stream_key = stream_key_for_shard(lease.shard)
        _, quiet_mode = await self.inspect_lag(lease.shard)

        batch = await self._redis.xreadgroup(
            self._group,
            lease.worker_id,
            {stream_key: ">"},
            count=self._batch_size,
            block=self._block_ms,
        )
        if not batch:
            await self.drain_stability_timers(lease)
            return 0

        processed = 0
        for _stream_name, entries in batch:
            for raw_id, raw_fields in entries:
                parsed = parse_shard_entry(raw_id, raw_fields)
                await self._handle_and_ack(lease, parsed, quiet_mode=quiet_mode)
                processed += 1
        await self.drain_stability_timers(lease)
        return processed

    async def drain_stability_timers(
        self,
        lease: ShardLease,
        *,
        now_ms: int | None = None,
    ) -> int:
        """Flush matured 800ms min-heap stability cards into fenced state and SessionOutbox."""
        flush_fn = getattr(self._processor, "flush_due_cards", None)
        if flush_fn is None:
            return 0

        matured = await flush_fn(now_ms=now_ms)
        for sess_uuid, item_fence, dedup_id, payload, tracked_card in matured:
            eff_fence = max(lease.fence_token, int(item_fence))
            snap = await self._state_store.load(sess_uuid)
            cards_copy = dict(snap.active_cards)
            ckey = f"{tracked_card.code_system}:{tracked_card.code}"
            if payload.get("superseded_code"):
                sup_key = f"{tracked_card.code_system}:{payload['superseded_code']}"
                if sup_key in cards_copy:
                    sup_dict = dict(cards_copy[sup_key])
                    sup_dict["status"] = "superseded"
                    sup_dict["superseded_by"] = tracked_card.code
                    cards_copy[sup_key] = sup_dict
            cards_copy[ckey] = tracked_card.to_dict()
            updated_snap = SessionStateSnapshot(
                session_id=snap.session_id,
                last_processed_seq=snap.last_processed_seq,
                fence_token=eff_fence,
                quiet_mode=snap.quiet_mode,
                speaker_roles=dict(snap.speaker_roles),
                recent_segments=snap.recent_segments,
                pending_questions=list(snap.pending_questions),
                active_cards=cards_copy,
                running_services=list(snap.running_services),
            )
            await self._state_store.commit(sess_uuid, updated_snap)
            await self._outbox.publish(
                sess_uuid,
                payload,
                fence_token=eff_fence,
                dedup_id=dedup_id,
            )
        return len(matured)

    async def _handle_and_ack(
        self,
        lease: ShardLease,
        entry: ShardStreamEntry,
        *,
        quiet_mode: bool,
    ) -> None:
        """Execute pipeline, commit fenced state + outbox, and XACK strictly last."""
        stream_key = stream_key_for_shard(lease.shard)
        current_state = await self._state_store.load(entry.session_id)
        was_quiet = current_state.quiet_mode

        if entry.kind == "speaker_rewind":
            rewound = current_state.with_rewound_speaker_roles(
                entry.speaker_roles or {},
                fence_token=lease.fence_token,
            )
            output = await self._processor.reprocess_rewound_window(
                rewound,
                fence_token=lease.fence_token,
            )
        else:
            # Idempotency shortcut: if a previous worker already committed state for this seq
            # before crashing right before XACK, do not mutate state twice — just verify
            # outbox events (deduped by dedup_id) and XACK!
            if entry.segment_id is None:
                await self._redis.xack(stream_key, self._group, entry.entry_id)
                return
            seg = await self._hydrator.get_segment(entry.session_id, entry.segment_id)
            if seg is None:
                logger.warning(
                    "streaming.segment_missing_in_db",
                    session_id=str(entry.session_id),
                    segment_id=str(entry.segment_id),
                )
                await self._redis.xack(stream_key, self._group, entry.entry_id)
                return
            output = await self._processor.process_segment(
                seg,
                current_state,
                fence_token=lease.fence_token,
                quiet_mode=quiet_mode,
            )

        # 1. Durable fenced state commit FIRST (raises FencingTokenRejectedError if zombie!)
        await self._state_store.commit(entry.session_id, output.updated_state)

        # 2. Emit quiet-mode transition notice if backpressure state flipped
        if quiet_mode != was_quiet:
            await self._outbox.publish(
                entry.session_id,
                {"type": "backpressure.quiet_mode", "quiet_mode": quiet_mode},
                fence_token=lease.fence_token,
                dedup_id=f"quiet:{entry.entry_id}:{int(quiet_mode)}",
            )

        # 3. Durable fenced + deduplicated Outbox commits SECOND
        for dedup_id, payload in output.outbox_events:
            await self._outbox.publish(
                entry.session_id,
                payload,
                fence_token=lease.fence_token,
                dedup_id=dedup_id,
            )

        # 4. XACK strictly LAST so crashes before step 3 are always recovered by XAUTOCLAIM!
        await self._redis.xack(stream_key, self._group, entry.entry_id)


class NlpWorkerSupervisor:
    """Multi-shard lease balancer, heartbeat renewer, and consumer loop supervisor."""

    def __init__(
        self,
        *,
        lease_manager: ShardLeaseManager,
        consumer: ShardConsumer,
        shard_count: int = DEFAULT_SHARD_COUNT,
        rebalance_interval_s: float = 1.0,
    ) -> None:
        self._leases = lease_manager
        self._consumer = consumer
        self._shard_count = shard_count
        self._rebalance_interval_s = rebalance_interval_s
        self._owned: dict[int, tuple[ShardLease, asyncio.Task[None]]] = {}
        self._stop_event = asyncio.Event()

    @property
    def owned_shards(self) -> frozenset[int]:
        return frozenset(self._owned.keys())

    async def run_until_stopped(self) -> None:
        """Continuously claim unowned shards and supervise per-shard loops until `stop()`."""
        try:
            while not self._stop_event.is_set():
                await self._claim_available_shards()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(
                        self._stop_event.wait(),
                        timeout=self._rebalance_interval_s,
                    )
        finally:
            await self._drain_all_shards()

    def stop(self) -> None:
        """Signal graceful drain of all owned shard loops."""
        self._stop_event.set()

    async def _claim_available_shards(self) -> None:
        # Prune any completed/faulted shard tasks first
        for shard, (_lease, task) in list(self._owned.items()):
            if task.done():
                self._owned.pop(shard, None)

        for shard in range(self._shard_count):
            if self._stop_event.is_set():
                break
            if shard in self._owned:
                continue
            lease = await self._leases.try_acquire(shard)
            if lease is not None:
                await self._consumer.ensure_group(shard)
                task = asyncio.create_task(self._run_single_shard(lease))
                self._owned[shard] = (lease, task)
                logger.info(
                    "streaming.shard_acquired",
                    worker_id=lease.worker_id,
                    shard=shard,
                    fence_token=lease.fence_token,
                )

    async def _run_single_shard(self, lease: ShardLease) -> None:
        lease_lost = asyncio.Event()

        async def _heartbeat() -> None:
            interval = self._leases.heartbeat_interval_s
            while not self._stop_event.is_set() and not lease_lost.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop_event.wait(), timeout=interval)
                if self._stop_event.is_set():
                    break
                still_owner = await self._leases.renew(lease)
                if not still_owner:
                    logger.warning(
                        "streaming.shard_lease_lost",
                        worker_id=lease.worker_id,
                        shard=lease.shard,
                        fence_token=lease.fence_token,
                    )
                    lease_lost.set()
                    break

        hb_task = asyncio.create_task(_heartbeat())
        try:
            await self._consumer.reclaim_pending(lease)
            while not self._stop_event.is_set() and not lease_lost.is_set():
                processed = await self._consumer.poll_once(lease)
                if processed == 0:
                    await asyncio.sleep(0.01)
        except FencingTokenRejectedError:
            logger.warning(
                "streaming.zombie_write_fenced",
                worker_id=lease.worker_id,
                shard=lease.shard,
                fence_token=lease.fence_token,
            )
        finally:
            lease_lost.set()
            hb_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await hb_task
            if self._stop_event.is_set():
                with contextlib.suppress(Exception):
                    await self._leases.release(lease)

    async def _drain_all_shards(self) -> None:
        tasks = [task for _lease, task in self._owned.values()]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._owned.clear()

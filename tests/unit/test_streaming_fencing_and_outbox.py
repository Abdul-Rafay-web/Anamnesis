"""Unit tests for CPU isolation, 16-shard routing, Lua fencing, Outbox, and consumer."""

from __future__ import annotations

import json
import os
import threading
from typing import Any
from uuid import UUID

import pytest

from anamnesis.domain.ids import new_id
from anamnesis.gateway.outbox import APPEND_FENCED_OUTBOX_LUA, SessionOutbox
from anamnesis.streaming.consumer import (
    HydratedSegment,
    Phase3PassthroughProcessor,
    ShardConsumer,
)
from anamnesis.streaming.executor import InferenceExecutor, pin_native_thread_limits
from anamnesis.streaming.lease import (
    ACQUIRE_SHARD_LEASE_LUA,
    RELEASE_SHARD_LEASE_LUA,
    RENEW_SHARD_LEASE_LUA,
    FencingTokenRejectedError,
    ShardLease,
    ShardLeaseManager,
)
from anamnesis.streaming.session_state import (
    COMMIT_FENCED_STATE_LUA,
    FencedSessionStateStore,
    RollingSegment,
    SessionStateSnapshot,
)
from anamnesis.streaming.shards import (
    parse_shard_entry,
    shard_for_session,
    stream_for_session,
)


class _InMemoryLuaRedis:
    """Deterministic emulator for our exact Redis Lua scripts, ZSETs, and Streams."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.zsets: dict[str, list[tuple[int, str]]] = {}
        self.published: list[tuple[str, str]] = []
        self.streams: dict[str, list[tuple[str, dict[str, str]]]] = {}
        self.pel: dict[str, dict[str, tuple[str, dict[str, str]]]] = {}
        self.cursors: dict[str, int] = {}

    def expire_lease(self, lease_key: str) -> None:
        """Simulate a lease expiring after a 16-second GC freeze."""
        self.kv.pop(lease_key, None)

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def zrangebyscore(self, name: str, min: str | int, max: str | int) -> list[str]:
        min_s = str(min)
        exclusive = min_s.startswith("(")
        floor_val = int(min_s[1:]) if exclusive else int(min_s)
        items = self.zsets.get(name, [])
        return [
            member
            for score, member in items
            if (score > floor_val if exclusive else score >= floor_val)
        ]

    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any:
        keys = [str(x) for x in keys_and_args[:numkeys]]
        argv = [str(x) for x in keys_and_args[numkeys:]]

        if script == ACQUIRE_SHARD_LEASE_LUA:
            lease_k, fence_k = keys
            worker_id = argv[0]
            owner = self.kv.get(lease_k)
            if owner is None:
                self.kv[lease_k] = worker_id
                fence = int(self.kv.get(fence_k, "0")) + 1
                self.kv[fence_k] = str(fence)
                return [1, fence]
            if owner == worker_id:
                fence = int(self.kv.get(fence_k, "0")) or 1
                self.kv[fence_k] = str(fence)
                return [1, fence]
            return [0, 0]

        if script == RENEW_SHARD_LEASE_LUA:
            lease_k, fence_k = keys
            worker_id, exp_fence = argv[0], int(argv[1])
            if self.kv.get(lease_k) == worker_id and int(self.kv.get(fence_k, "0")) == exp_fence:
                return 1
            return 0

        if script == RELEASE_SHARD_LEASE_LUA:
            lease_k, fence_k = keys
            worker_id, exp_fence = argv[0], int(argv[1])
            if self.kv.get(lease_k) == worker_id and int(self.kv.get(fence_k, "0")) == exp_fence:
                self.kv.pop(lease_k, None)
                return 1
            return 0

        if script == COMMIT_FENCED_STATE_LUA:
            state_k, state_fence_k, shard_fence_k = keys
            inc_fence, payload = int(argv[0]), argv[1]
            stored_f = int(self.kv.get(state_fence_k, "0"))
            shard_f = int(self.kv.get(shard_fence_k, "0"))
            if inc_fence < stored_f or inc_fence < shard_f:
                return 0
            self.kv[state_fence_k] = str(inc_fence)
            self.kv[state_k] = payload
            return 1

        if script == APPEND_FENCED_OUTBOX_LUA:
            zset_k, seq_k, dedup_k, state_f_k, shard_f_k = keys
            inc_fence = int(argv[0])
            dedup_id, base_json, pub_ch, max_ev = argv[1], argv[2], argv[3], int(argv[4])
            if inc_fence > 0:
                if inc_fence < int(self.kv.get(state_f_k, "0")) or inc_fence < int(
                    self.kv.get(shard_f_k, "0")
                ):
                    return [0, 0, ""]
            hmap = self.hashes.setdefault(dedup_k, {})
            if dedup_id and dedup_id in hmap:
                ex_seq = int(hmap[dedup_id])
                found = [m for sc, m in self.zsets.get(zset_k, []) if sc == ex_seq]
                return [2, ex_seq, found[0] if found else ""]

            seq = int(self.kv.get(seq_k, "0")) + 1
            self.kv[seq_k] = str(seq)
            doc = json.loads(base_json)
            doc["outbox_seq"] = seq
            encoded = json.dumps(doc, separators=(",", ":"))
            zlist = self.zsets.setdefault(zset_k, [])
            zlist.append((seq, encoded))
            if len(zlist) > max_ev:
                del zlist[: len(zlist) - max_ev]
            if dedup_id:
                hmap[dedup_id] = str(seq)
            self.published.append((pub_ch, encoded))
            return [1, seq, encoded]

        msg = "Unknown Lua script"
        raise AssertionError(msg)

    async def xadd(
        self,
        name: str,
        fields: dict[str, str],
        *,
        maxlen: int | None = None,
        approximate: bool = True,
    ) -> str:
        items = self.streams.setdefault(name, [])
        eid = f"{len(items) + 1}-0"
        items.append((eid, dict(fields)))
        return eid

    async def xgroup_create(
        self, name: str, groupname: str, id: str = "0", mkstream: bool = False
    ) -> None:
        self.streams.setdefault(name, [])

    async def xpending(self, name: str, groupname: str) -> dict[str, int]:
        return {"pending": len(self.pel.get(name, {}))}

    async def xautoclaim(
        self,
        name: str,
        groupname: str,
        consumername: str,
        min_idle_time: int,
        start_id: str = "0-0",
        count: int | None = None,
    ) -> tuple[str, list[tuple[str, dict[str, str]]]]:
        pending_map = self.pel.get(name, {})
        claimed = [(eid, fields) for eid, (_owner, fields) in list(pending_map.items())]
        for eid, fields in claimed:
            pending_map[eid] = (consumername, fields)
        return ("0-0", claimed)

    async def xreadgroup(
        self,
        groupname: str,
        consumername: str,
        streams: dict[str, str],
        count: int | None = None,
        block: int | None = None,
    ) -> list[tuple[str, list[tuple[str, dict[str, str]]]]]:
        out: list[tuple[str, list[tuple[str, dict[str, str]]]]] = []
        for sname in streams:
            all_items = self.streams.get(sname, [])
            idx = self.cursors.get(sname, 0)
            limit = count or 32
            batch = all_items[idx : idx + limit]
            self.cursors[sname] = idx + len(batch)
            if batch:
                pel_map = self.pel.setdefault(sname, {})
                for eid, fields in batch:
                    pel_map[eid] = (consumername, fields)
                out.append((sname, batch))
        return out

    async def xack(self, name: str, groupname: str, *ids: str) -> int:
        pel_map = self.pel.get(name, {})
        acked = 0
        for eid in ids:
            if eid in pel_map:
                del pel_map[eid]
                acked += 1
        return acked


class _FakeHydrator:
    def __init__(self, segments: dict[UUID, HydratedSegment]) -> None:
        self._segments = segments

    async def get_segment(self, session_id: UUID, segment_id: UUID) -> HydratedSegment | None:
        return self._segments.get(segment_id)


async def test_thread_pinning_and_cpu_executor_runs_off_event_loop_thread() -> None:
    applied = pin_native_thread_limits(overwrite=True)
    assert applied["OMP_NUM_THREADS"] == "1"
    assert os.environ["ORT_INTRA_OP_NUM_THREADS"] == "2"

    loop_tid = threading.get_ident()
    executor = InferenceExecutor(max_workers=2)
    try:
        worker_tid = await executor.run_cpu(threading.get_ident)
        assert worker_tid != loop_tid
    finally:
        executor.shutdown(wait=True)


def test_deterministic_16_shard_routing_and_12_turn_window_cap() -> None:
    sid = new_id()
    shard = shard_for_session(sid, 16)
    assert 0 <= shard < 16
    assert stream_for_session(sid, 16) == f"anamnesis:seg:{shard}"
    assert shard_for_session(sid, 16) == shard  # Strictly deterministic

    snap = SessionStateSnapshot(session_id=str(sid))
    for seq in range(1, 18):
        snap = snap.append_segment(
            RollingSegment(
                segment_id=str(new_id()),
                seq=seq,
                speaker=0,
                role="clinician",
                start_ms=seq * 100,
                end_ms=(seq + 1) * 100,
                text_redacted=f"turn {seq}",
            ),
            fence_token=1,
        )
    assert len(snap.recent_segments) == 12
    assert snap.recent_segments[0].seq == 6
    assert snap.recent_segments[-1].seq == 17


async def test_split_brain_zombie_worker_blocked_by_monotonic_fencing_token() -> None:
    redis = _InMemoryLuaRedis()
    state_store = FencedSessionStateStore(redis)
    outbox = SessionOutbox(redis)
    session_id = new_id()
    shard = shard_for_session(session_id, 16)

    worker_a = ShardLeaseManager(redis, worker_id="worker-A", ttl_ms=15_000)
    worker_b = ShardLeaseManager(redis, worker_id="worker-B", ttl_ms=15_000)

    # 1. Worker A acquires shard -> fence_token = 1
    lease_a = await worker_a.try_acquire(shard)
    assert lease_a is not None and lease_a.fence_token == 1

    # Worker B cannot steal an active lease
    assert await worker_b.try_acquire(shard) is None

    # 2. Simulate Worker A freezing past TTL -> lease key expires!
    redis.expire_lease(f"anamnesis:lease:{shard}")

    # 3. Worker B takes over -> fence_token atomically increments to 2!
    lease_b = await worker_b.try_acquire(shard)
    assert lease_b is not None and lease_b.fence_token == 2

    # Worker B commits valid state with fence = 2
    valid_snap = SessionStateSnapshot(
        session_id=str(session_id),
        last_processed_seq=5,
        fence_token=lease_b.fence_token,
    )
    await state_store.commit(session_id, valid_snap)

    # 4. Zombie Worker A wakes up and tries to renew, commit state, or emit outbox cards -> BLOCKED!
    assert await worker_a.renew(lease_a) is False

    zombie_snap = SessionStateSnapshot(
        session_id=str(session_id),
        last_processed_seq=1,
        fence_token=lease_a.fence_token,
    )
    with pytest.raises(FencingTokenRejectedError):
        await state_store.commit(session_id, zombie_snap)

    with pytest.raises(FencingTokenRejectedError):
        await outbox.publish(
            session_id,
            {"type": "card.proposed", "code": "M25.561"},
            fence_token=lease_a.fence_token,
        )

    # Stored state remains Worker B's seq=5 untouched!
    recovered = await state_store.load(session_id)
    assert recovered.last_processed_seq == 5
    assert recovered.fence_token == 2


async def test_xautoclaim_crash_recovery_speaker_rewind_and_quiet_mode_backpressure() -> None:
    redis = _InMemoryLuaRedis()
    state_store = FencedSessionStateStore(redis)
    outbox = SessionOutbox(redis)
    executor = InferenceExecutor(max_workers=1)

    session_id = new_id()
    shard = shard_for_session(session_id, 16)
    stream_key = stream_for_session(session_id, 16)
    seg1_id = new_id()
    seg2_id = new_id()

    hydrator = _FakeHydrator(
        {
            seg1_id: HydratedSegment(
                segment_id=seg1_id,
                session_id=session_id,
                seq=1,
                speaker=0,
                role="unknown",
                start_ms=0,
                end_ms=900,
                text_redacted="Any knee pain?",
            ),
            seg2_id: HydratedSegment(
                segment_id=seg2_id,
                session_id=session_id,
                seq=2,
                speaker=1,
                role="unknown",
                start_ms=1000,
                end_ms=2000,
                text_redacted="Haan, right knee dard.",
            ),
        }
    )

    try:
        await redis.xadd(
            stream_key,
            {"kind": "segment", "session": str(session_id), "seq": "1", "segment_id": str(seg1_id)},
        )
        await redis.xadd(
            stream_key,
            {"kind": "segment", "session": str(session_id), "seq": "2", "segment_id": str(seg2_id)},
        )
        await redis.xadd(
            stream_key,
            {
                "kind": "speaker_rewind",
                "session": str(session_id),
                "seq": "0",
                "speaker_roles": json.dumps({"0": "clinician", "1": "patient"}),
            },
        )

        # Simulate dead worker-1 reading entry 1 into PEL and dying (`kill -9`) before processing!
        await redis.xreadgroup("nlp", "dead-worker-1", {stream_key: ">"}, count=1)
        assert (await redis.xpending(stream_key, "nlp"))["pending"] == 1

        consumer = ShardConsumer(
            redis=redis,
            state_store=state_store,
            outbox=outbox,
            hydrator=hydrator,
            processor=Phase3PassthroughProcessor(executor),
            backpressure_lag_threshold=200,
        )
        lease = ShardLease(shard=shard, worker_id="live-worker-2", fence_token=1, ttl_ms=15_000)

        # 1. Worker-2 reclaims entry 1 via XAUTOCLAIM and processes remaining entries
        reclaimed = await consumer.reclaim_pending(lease)
        assert reclaimed == 1
        processed = await consumer.poll_once(lease)
        assert processed == 2
        assert (await redis.xpending(stream_key, "nlp"))["pending"] == 0

        # 2. Verify rolling state has both segments rewound to exact speaker roles!
        snap = await state_store.load(session_id)
        assert [s.role for s in snap.recent_segments] == ["clinician", "patient"]

        # 3. Verify Outbox replay from last_seen_seq=1 returns only events 2 and 3!
        all_events = await outbox.replay_since(session_id, last_seen_seq=0)
        assert [e["outbox_seq"] for e in all_events] == [1, 2, 3]
        missed = await outbox.replay_since(session_id, last_seen_seq=1)
        assert [e["outbox_seq"] for e in missed] == [2, 3]

        # 4. Verify idempotent dedup: publishing the same dedup_id again does NOT duplicate!
        dup = await outbox.publish(
            session_id,
            {"type": "nlp.segment_processed", "seq": 1},
            fence_token=1,
            dedup_id="seg_ack:1",
        )
        assert dup.deduplicated is True
        assert dup.outbox_seq == 1

        # 5. Verify XPENDING > threshold triggers Quiet-Mode backpressure
        low_thresh_consumer = ShardConsumer(
            redis=redis,
            state_store=state_store,
            outbox=outbox,
            hydrator=hydrator,
            processor=Phase3PassthroughProcessor(executor),
            backpressure_lag_threshold=0,
        )
        redis.pel[stream_key] = {"99-0": ("w", {})}
        lag, quiet = await low_thresh_consumer.inspect_lag(shard)
        assert lag == 1 and quiet is True
    finally:
        executor.shutdown(wait=True)


def test_parse_shard_entry_handles_bytes_and_strings() -> None:
    sid = new_id()
    parsed = parse_shard_entry(
        b"42-0",
        {b"kind": b"speaker_rewind", b"session": str(sid).encode(), b"seq": b"0"},
    )
    assert parsed.entry_id == "42-0"
    assert parsed.kind == "speaker_rewind"
    assert parsed.session_id == sid

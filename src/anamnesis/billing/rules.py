"""Pure zero-I/O millisecond pause set-subtraction & CMS 8-Minute / AMA Midpoint rules.

Implements LLD v2.0 Section 9 & Safeguard #7:
  1. Exact Millisecond Interval Difference:
       `active_ranges = [start_ms, end_ms) \\ union(pause_ranges)`
     Overlapping, unsorted, or open-ended pauses are merged into disjoint intervals first
     so paused milliseconds can NEVER be subtracted twice or produce negative durations!
  2. Parameterized `MinutePolicy`:
       - `floor_whole_minutes`: `total_active_ms // 60_000`
       - `round_half_up`: `(total_active_ms + 30_000) // 60_000`
  3. Exact Payer Timed-Unit Allocation:
       - `CMS_8_MINUTE` (Medicare Total-Time Method): Sums all timed minutes first, computes
         total 15-min units (`8..22 -> 1`, `23..37 -> 2`, `38..52 -> 3`, ...), grants full
         `m // 15` blocks per code, and distributes remaining units by
         `(-(m % 15), -m, code_asc)`.
       - `AMA_MIDPOINT` (Commercial Rule of 8s): Applies the 8-minute midpoint threshold
         independently to each timed code (`leftovers never combine across codes`).
  4. Ethical Compliance Guard: Exposes confirmed `minutes` and `units` ONLY — never
     `"minutes_to_next_unit"` nudges!
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from anamnesis.domain.enums import MinutePolicy, TimedRule
from anamnesis.domain.errors import ValidationError

BILLING_ENGINE_VERSION = "2.0.0"
MS_PER_MINUTE = 60_000


@dataclass(frozen=True, slots=True)
class MsInterval:
    """Half-open millisecond interval `[start_ms, end_ms)` with `0 <= start_ms <= end_ms`."""

    start_ms: int
    end_ms: int

    def __post_init__(self) -> None:
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            msg = f"Invalid millisecond interval [{self.start_ms}, {self.end_ms})"
            raise ValidationError(msg)

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True, slots=True)
class ServiceSliceInput:
    """Confirmed (running or closed) therapy service segment passed to the pure engine."""

    cpt_code: str
    is_timed: bool
    start_ms: int
    end_ms: int


@dataclass(frozen=True, slots=True)
class AllocatedLine:
    """Pure computed CPT billing line prior to modifier/pointer attachment."""

    cpt_code: str
    is_timed: bool
    active_ms: int
    minutes: int
    units: int


@dataclass(frozen=True, slots=True)
class AllocationResult:
    """Complete deterministic output of the pure billing allocator."""

    timed_rule: TimedRule
    minute_policy: MinutePolicy
    engine_version: str
    total_timed_minutes: int
    total_timed_units: int
    lines: tuple[AllocatedLine, ...]
    tie_broken_codes: tuple[str, ...] = ()


def merge_intervals(intervals: list[MsInterval] | tuple[MsInterval, ...]) -> list[MsInterval]:
    """Merge arbitrary overlapping/adjacent intervals into sorted disjoint intervals."""
    non_empty = [iv for iv in intervals if iv.end_ms > iv.start_ms]
    if not non_empty:
        return []
    ordered = sorted(non_empty, key=lambda iv: (iv.start_ms, iv.end_ms))
    merged: list[MsInterval] = [ordered[0]]
    for cur in ordered[1:]:
        prev = merged[-1]
        if cur.start_ms <= prev.end_ms:
            merged[-1] = MsInterval(prev.start_ms, max(prev.end_ms, cur.end_ms))
        else:
            merged.append(cur)
    return merged


def subtract_pauses(
    service: MsInterval,
    pauses: list[MsInterval] | tuple[MsInterval, ...],
) -> list[MsInterval]:
    """Compute exact half-open set difference `service \\ union(pauses)`."""
    if service.duration_ms == 0:
        return []
    disjoint_pauses = merge_intervals(pauses)
    if not disjoint_pauses:
        return [service]

    remaining: list[MsInterval] = []
    cursor = service.start_ms

    for pause in disjoint_pauses:
        if pause.end_ms <= cursor:
            continue
        if pause.start_ms >= service.end_ms:
            break
        if pause.start_ms > cursor:
            remaining.append(MsInterval(cursor, min(pause.start_ms, service.end_ms)))
        cursor = max(cursor, pause.end_ms)
        if cursor >= service.end_ms:
            break

    if cursor < service.end_ms:
        remaining.append(MsInterval(cursor, service.end_ms))
    return remaining


def compute_active_ms(
    start_ms: int,
    end_ms: int,
    pauses: list[MsInterval] | tuple[MsInterval, ...],
) -> int:
    """Return exact active milliseconds inside `[start_ms, end_ms)` outside all `pauses`."""
    pieces = subtract_pauses(MsInterval(start_ms, end_ms), pauses)
    return sum(p.duration_ms for p in pieces)


def ms_to_billable_minutes(
    active_ms: int,
    policy: MinutePolicy = MinutePolicy.FLOOR_WHOLE_MINUTES,
) -> int:
    """Convert total active milliseconds for a CPT code into integer billable minutes."""
    if active_ms <= 0:
        return 0
    if policy == MinutePolicy.ROUND_HALF_UP:
        return (active_ms + (MS_PER_MINUTE // 2)) // MS_PER_MINUTE
    return active_ms // MS_PER_MINUTE


def units_for_minutes(minutes: int) -> int:
    """Standard 15-minute midpoint unit table (`<8 -> 0`, `8..22 -> 1`, `23..37 -> 2`, ...)."""
    if minutes < 8:
        return 0
    return (minutes // 15) + (1 if (minutes % 15) >= 8 else 0)


def allocate_cms_units(
    minutes_by_code: dict[str, int],
    *,
    preferred_tie_codes: tuple[str, ...] | list[str] = (),
) -> tuple[dict[str, int], tuple[str, ...]]:
    """Allocate timed 15-minute units under Medicare's CMS 8-Minute Total-Time Rule."""
    positive = {c: m for c, m in minutes_by_code.items() if m > 0}
    if not positive:
        return {}, ()

    total_minutes = sum(positive.values())
    total_units = units_for_minutes(total_minutes)
    if total_units == 0:
        return {}, ()

    units: dict[str, int] = {c: m // 15 for c, m in positive.items()}
    remaining_units = total_units - sum(units.values())

    pref_rank = {code: idx for idx, code in enumerate(preferred_tie_codes)}
    remainder_candidates = [c for c, m in positive.items() if (m % 15) > 0]
    remainder_candidates.sort(
        key=lambda c: (
            -(positive[c] % 15),
            -positive[c],
            pref_rank.get(c, len(pref_rank)),
            c,
        )
    )

    ties: list[str] = []
    if 0 < remaining_units < len(remainder_candidates):
        cutoff_code = remainder_candidates[remaining_units - 1]
        next_code = remainder_candidates[remaining_units]
        cutoff_key = (positive[cutoff_code] % 15, positive[cutoff_code])
        next_key = (positive[next_code] % 15, positive[next_code])
        if cutoff_key == next_key:
            ties = [
                c for c in remainder_candidates if (positive[c] % 15, positive[c]) == cutoff_key
            ]

    for c in remainder_candidates[: max(0, remaining_units)]:
        units[c] += 1

    return {c: u for c, u in sorted(units.items()) if u > 0}, tuple(sorted(ties))


def allocate_ama_units(minutes_by_code: dict[str, int]) -> dict[str, int]:
    """Allocate timed 15-minute units under the Commercial AMA Midpoint Rule (per-code)."""
    out: dict[str, int] = {}
    for code, mins in sorted(minutes_by_code.items()):
        u = units_for_minutes(mins)
        if u > 0:
            out[code] = u
    return out


def compute_billing_allocation(
    services: list[ServiceSliceInput] | tuple[ServiceSliceInput, ...],
    *,
    pauses: list[MsInterval] | tuple[MsInterval, ...] = (),
    timed_rule: TimedRule = TimedRule.CMS_8_MINUTE,
    minute_policy: MinutePolicy = MinutePolicy.FLOOR_WHOLE_MINUTES,
    preferred_tie_codes: tuple[str, ...] | list[str] = (),
) -> AllocationResult:
    """Pure end-to-end calculation from service slices + pauses -> billable CPT lines."""
    disjoint_pauses = merge_intervals(pauses)

    timed_ms_by_code: dict[str, int] = defaultdict(int)
    untimed_ms_by_code: dict[str, int] = defaultdict(int)
    untimed_codes_seen: set[str] = set()

    for svc in services:
        if svc.end_ms < svc.start_ms:
            msg = f"Service {svc.cpt_code} end_ms ({svc.end_ms}) < start_ms ({svc.start_ms})"
            raise ValidationError(msg)
        act_ms = compute_active_ms(svc.start_ms, svc.end_ms, disjoint_pauses)
        if svc.is_timed:
            timed_ms_by_code[svc.cpt_code] += act_ms
        else:
            untimed_codes_seen.add(svc.cpt_code)
            untimed_ms_by_code[svc.cpt_code] += act_ms

    timed_mins_by_code: dict[str, int] = {
        code: ms_to_billable_minutes(ms_val, minute_policy)
        for code, ms_val in timed_ms_by_code.items()
    }

    if timed_rule == TimedRule.CMS_8_MINUTE:
        timed_units_map, tie_codes = allocate_cms_units(
            timed_mins_by_code,
            preferred_tie_codes=preferred_tie_codes,
        )
    else:
        timed_units_map = allocate_ama_units(timed_mins_by_code)
        tie_codes = ()

    lines: list[AllocatedLine] = []
    # 1. Untimed evaluations / modalities (1 unit per distinct confirmed untimed code)
    for u_code in sorted(untimed_codes_seen):
        u_ms = untimed_ms_by_code[u_code]
        lines.append(
            AllocatedLine(
                cpt_code=u_code,
                is_timed=False,
                active_ms=u_ms,
                minutes=ms_to_billable_minutes(u_ms, minute_policy),
                units=1,
            )
        )

    # 2. Timed 15-minute procedures that earned >= 1 billable unit
    for t_code, u_count in sorted(timed_units_map.items()):
        lines.append(
            AllocatedLine(
                cpt_code=t_code,
                is_timed=True,
                active_ms=timed_ms_by_code[t_code],
                minutes=timed_mins_by_code[t_code],
                units=u_count,
            )
        )

    return AllocationResult(
        timed_rule=timed_rule,
        minute_policy=minute_policy,
        engine_version=BILLING_ENGINE_VERSION,
        total_timed_minutes=sum(timed_mins_by_code.values()),
        total_timed_units=sum(timed_units_map.values()),
        lines=tuple(lines),
        tie_broken_codes=tie_codes,
    )

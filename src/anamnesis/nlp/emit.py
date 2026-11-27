"""Non-blocking `O(1)` min-heap 800ms stability hold & anti-fatigue card emission engine.

Implements LLD v2.0 Section 7 & Safeguard #2:
  1. NEVER `await asyncio.sleep(0.8)` inside the Redis Stream consumer!
     Instead, candidate cards enter a per-worker `StabilityHoldHeap` keyed by
     `fire_at_monotonic_ms`. Stream consumption continues immediately in `< 0.1 ms`.
  2. Self-corrections or late negations arriving inside the 800ms window cancel or morph
     the pending heap entry in `O(1)` via lazy version invalidation — preventing wrong-side
     card flickers on the clinician's screen!
  3. Full LLD Section 7 anti-fatigue policy:
     - Respects declined codes unless `p >= redisplay_after_decline` (`0.92`).
     - One open card per `(code_system, code)` (`UPDATE` on new evidence or `+0.10` jump).
     - Sibling specificity upgrade (`SUPERSEDE` generic `M25` sibling when `M25.561` arrives).
     - Sticky `ACCEPTED` cards: contradictions never delete an accepted code; they set
       `check_this = True` (`FLAG_REVIEW`).
     - Max `max_cards_per_minute = 3` per rolling 60s window (`QUEUE` overflow / Quiet Mode).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from anamnesis.config import EmitSettings
from anamnesis.domain.enums import CardStatus, CodeSystem


class EmitAction(StrEnum):
    NONE = "none"
    PROPOSE = "propose"
    UPDATE = "update"
    SUPERSEDE = "supersede"
    QUEUE = "queue"
    RETRACT = "retract"
    FLAG_REVIEW = "flag_review"


@dataclass(frozen=True, slots=True)
class CandidateProposal:
    """Calibrated candidate evaluated by the card emission policy."""

    session_id: str
    code_system: CodeSystem
    code: str
    label: str
    calibrated_prob: float
    evidence_segment_id: str
    evidence_start: int
    evidence_end: int
    evidence_quote: str
    canonical_concept: str
    body_site: str | None = None
    laterality: str = "unspecified"


@dataclass(frozen=True, slots=True)
class TrackedCardState:
    """Compact per-card state stored inside `SessionStateSnapshot.active_cards`."""

    suggestion_id: str
    code_system: str
    code: str
    label: str
    confidence: float
    status: str  # CardStatus value
    evidence_segment_id: str
    evidence_start: int
    evidence_end: int
    evidence_quote: str
    canonical_concept: str
    shown_at_ms: int
    check_this: bool = False
    superseded_by: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "suggestion_id": self.suggestion_id,
            "code_system": self.code_system,
            "code": self.code,
            "label": self.label,
            "confidence": self.confidence,
            "status": self.status,
            "evidence_segment_id": self.evidence_segment_id,
            "evidence_start": self.evidence_start,
            "evidence_end": self.evidence_end,
            "evidence_quote": self.evidence_quote,
            "canonical_concept": self.canonical_concept,
            "shown_at_ms": self.shown_at_ms,
            "check_this": self.check_this,
            "superseded_by": self.superseded_by,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrackedCardState:
        return cls(
            suggestion_id=str(raw["suggestion_id"]),
            code_system=str(raw["code_system"]),
            code=str(raw["code"]),
            label=str(raw["label"]),
            confidence=float(raw["confidence"]),
            status=str(raw["status"]),
            evidence_segment_id=str(raw["evidence_segment_id"]),
            evidence_start=int(raw["evidence_start"]),
            evidence_end=int(raw["evidence_end"]),
            evidence_quote=str(raw["evidence_quote"]),
            canonical_concept=str(raw.get("canonical_concept", "")),
            shown_at_ms=int(raw.get("shown_at_ms", 0)),
            check_this=bool(raw.get("check_this", False)),
            superseded_by=raw.get("superseded_by"),
        )


@dataclass(frozen=True, slots=True)
class EmissionDecision:
    """Outcome of `decide_card_action`."""

    action: EmitAction
    proposal: CandidateProposal
    target_card: TrackedCardState | None = None


def card_state_key(code_system: str | CodeSystem, code: str) -> str:
    sys_str = code_system.value if isinstance(code_system, CodeSystem) else code_system
    return f"{sys_str}:{code}"


def _icd_category(code: str) -> str:
    return code.split(".", 1)[0][:3].upper()


def decide_card_action(
    active_cards: dict[str, dict[str, Any]],
    proposal: CandidateProposal,
    cfg: EmitSettings,
    *,
    now_ms: int,
    quiet_mode: bool = False,
) -> EmissionDecision:
    """Pure deterministic LLD Section 7 card emission policy."""
    key = card_state_key(proposal.code_system, proposal.code)
    p = proposal.calibrated_prob
    parsed_cards = {k: TrackedCardState.from_dict(v) for k, v in active_cards.items()}

    existing = parsed_cards.get(key)
    if existing is not None:
        if existing.status == CardStatus.DECLINED.value:
            if p < cfg.redisplay_after_decline:
                return EmissionDecision(EmitAction.NONE, proposal, existing)
            # Exceptionally strong new evidence (`>= 0.92`) re-proposes after decline
            return EmissionDecision(EmitAction.PROPOSE, proposal, existing)

        if existing.status in {CardStatus.PROPOSED.value, CardStatus.ACCEPTED.value}:
            new_ev = proposal.evidence_segment_id != existing.evidence_segment_id
            if new_ev or (p - existing.confidence) >= 0.10:
                return EmissionDecision(EmitAction.UPDATE, proposal, existing)
            return EmissionDecision(EmitAction.NONE, proposal, existing)

    if p < cfg.show_threshold:
        return EmissionDecision(EmitAction.NONE, proposal)

    # Check open sibling in the same 3-character ICD-10 category (e.g., M25 -> M25.561)
    prop_cat = _icd_category(proposal.code)
    for other_key, card in parsed_cards.items():
        if other_key == key:
            continue
        if (
            card.code_system == proposal.code_system.value
            and card.status == CardStatus.PROPOSED.value
            and _icd_category(card.code) == prop_cat
        ):
            if p > card.confidence:
                return EmissionDecision(EmitAction.SUPERSEDE, proposal, card)
            return EmissionDecision(EmitAction.NONE, proposal, card)

    if quiet_mode:
        return EmissionDecision(EmitAction.QUEUE, proposal)

    shown_recent = sum(
        1
        for c in parsed_cards.values()
        if c.status in {CardStatus.PROPOSED.value, CardStatus.ACCEPTED.value}
        and c.shown_at_ms > 0
        and (now_ms - c.shown_at_ms) < 60_000
    )
    if shown_recent >= cfg.max_cards_per_minute:
        return EmissionDecision(EmitAction.QUEUE, proposal)

    return EmissionDecision(EmitAction.PROPOSE, proposal)


def handle_contradiction_on_active_cards(
    active_cards: dict[str, dict[str, Any]],
    *,
    canonical_concept: str,
) -> list[tuple[EmitAction, TrackedCardState]]:
    """Apply LLD sticky-accept rule when a previously affirmed finding is retracted/negated."""
    outcomes: list[tuple[EmitAction, TrackedCardState]] = []
    for key, raw in list(active_cards.items()):
        card = TrackedCardState.from_dict(raw)
        if card.canonical_concept != canonical_concept:
            continue
        if card.status == CardStatus.ACCEPTED.value:
            # Accepted is sticky! Never silently delete; flag `check_this = True`
            flagged = TrackedCardState(
                suggestion_id=card.suggestion_id,
                code_system=card.code_system,
                code=card.code,
                label=card.label,
                confidence=card.confidence,
                status=card.status,
                evidence_segment_id=card.evidence_segment_id,
                evidence_start=card.evidence_start,
                evidence_end=card.evidence_end,
                evidence_quote=card.evidence_quote,
                canonical_concept=card.canonical_concept,
                shown_at_ms=card.shown_at_ms,
                check_this=True,
                superseded_by=card.superseded_by,
            )
            active_cards[key] = flagged.to_dict()
            outcomes.append((EmitAction.FLAG_REVIEW, flagged))
        elif card.status in {CardStatus.PROPOSED.value, CardStatus.UNREVIEWED.value}:
            retracted = TrackedCardState(
                suggestion_id=card.suggestion_id,
                code_system=card.code_system,
                code=card.code,
                label=card.label,
                confidence=card.confidence,
                status=CardStatus.RETRACTED.value,
                evidence_segment_id=card.evidence_segment_id,
                evidence_start=card.evidence_start,
                evidence_end=card.evidence_end,
                evidence_quote=card.evidence_quote,
                canonical_concept=card.canonical_concept,
                shown_at_ms=card.shown_at_ms,
                check_this=card.check_this,
                superseded_by=card.superseded_by,
            )
            active_cards[key] = retracted.to_dict()
            outcomes.append((EmitAction.RETRACT, retracted))
    return outcomes


@dataclass(frozen=True, slots=True)
class HeldCardItem:
    """Pending card held in the `O(1)` stability min-heap until `fire_at_ms`."""

    fire_at_ms: int
    version: int
    fence_token: int
    decision: EmissionDecision


class StabilityHoldHeap:
    """Non-blocking `O(1)` lookup / `O(log N)` min-heap timer wheel (Safeguard #2)."""

    def __init__(self, *, hold_ms: int = 800) -> None:
        if hold_ms < 0:
            msg = f"hold_ms must be >= 0, got {hold_ms}"
            raise ValueError(msg)
        self._hold_ms = hold_ms
        self._heap: list[tuple[int, int, str]] = []
        self._active: dict[str, HeldCardItem] = {}
        self._seq = 0

    @property
    def hold_ms(self) -> int:
        return self._hold_ms

    def __len__(self) -> int:
        return len(self._active)

    @staticmethod
    def _composite_key(session_id: str, code_system: str | CodeSystem, code: str) -> str:
        sys_str = code_system.value if isinstance(code_system, CodeSystem) else code_system
        return f"{session_id}:{sys_str}:{code}"

    def push(
        self,
        decision: EmissionDecision,
        *,
        now_ms: int,
        fence_token: int,
        hold_ms_override: int | None = None,
    ) -> HeldCardItem:
        """Schedule `decision` to fire at `now_ms + hold_ms` without blocking."""
        self._seq += 1
        delay = self._hold_ms if hold_ms_override is None else hold_ms_override
        fire_at = now_ms + delay
        prop = decision.proposal
        ckey = self._composite_key(prop.session_id, prop.code_system, prop.code)
        item = HeldCardItem(
            fire_at_ms=fire_at,
            version=self._seq,
            fence_token=fence_token,
            decision=decision,
        )
        self._active[ckey] = item
        heapq.heappush(self._heap, (fire_at, self._seq, ckey))
        return item

    def cancel_by_concept(self, session_id: str, canonical_concept: str) -> list[HeldCardItem]:
        """Cancel any held card for `(session_id, canonical_concept)` in `O(1)` per match!"""
        cancelled: list[HeldCardItem] = []
        prefix = f"{session_id}:"
        for ckey in [k for k in self._active if k.startswith(prefix)]:
            item = self._active[ckey]
            if item.decision.proposal.canonical_concept == canonical_concept:
                cancelled.append(self._active.pop(ckey))
        return cancelled

    def cancel_code(
        self, session_id: str, code_system: str | CodeSystem, code: str
    ) -> HeldCardItem | None:
        """Cancel a specific held card in strict `O(1)` time."""
        ckey = self._composite_key(session_id, code_system, code)
        return self._active.pop(ckey, None)

    def next_fire_at_ms(self) -> int | None:
        """Peek earliest valid `fire_at_ms`, discarding stale cancelled heap nodes."""
        while self._heap:
            fire_at, ver, ckey = self._heap[0]
            current = self._active.get(ckey)
            if current is not None and current.version == ver:
                return fire_at
            heapq.heappop(self._heap)
        return None

    def pop_due(self, now_ms: int) -> list[HeldCardItem]:
        """Pop all matured cards (`fire_at_ms <= now_ms`) in chronological order."""
        matured: list[HeldCardItem] = []
        while self._heap:
            fire_at, ver, ckey = self._heap[0]
            if fire_at > now_ms:
                break
            heapq.heappop(self._heap)
            current = self._active.get(ckey)
            if current is not None and current.version == ver:
                del self._active[ckey]
                matured.append(current)
        return matured

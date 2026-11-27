"""2-turn conversational self-correction and late-negation engine.

Handles real bedside speech repairs within 2 patient turns:
  1. Laterality / Body-Site Self-Correction:
     - Turn 1: "My right shoulder has been aching all week." -> affirmed (shoulder, right)
     - Turn 2: "Sorry, I mean my left shoulder." (or "No, the other one!")
     -> Updates the prior finding in place (`right -> left`) and emits `finding.corrected`
        so the UI morphs the existing card instead of showing two conflicting shoulder cards!
  2. Late Negation:
     - Turn 1: "I had sharp pain in my ankle." -> affirmed (ankle, pain)
     - Turn 2: "Actually it went away and doesn't hurt anymore."
     -> Retracts the prior affirmed finding (`AFFIRMED -> NEGATED`, `eligible = False`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from anamnesis.domain.enums import CtxStatus
from anamnesis.nlp.context_rules import ResolvedEntity
from anamnesis.nlp.target_rules import (
    BODY_SITE_PATTERNS,
    LATERALITY_PATTERNS,
    LateralityValue,
)
from anamnesis.streaming.session_state import RollingSegment

_CORRECTION_CUE_RE = re.compile(
    r"\b(?:actually|sorry|i\s+mean|i\s+meant|wait|my\s+bad|correction|"
    r"no[,\s]+the\s+other|the\s+other\s+(?:one|side|knee|shoulder|leg|arm|ankle|wrist|hip)|"
    r"not\s+(?:the\s+)?(?:right|left)|mera\s+matlab|galti\s+se|doosra|doosri|"
    r"(?:seedha|dahina|baya|ulta)\s+nahi)\b",
    re.IGNORECASE,
)

_OTHER_SIDE_FLIP_RE = re.compile(
    r"\b(?:the\s+other\s+(?:one|side|knee|shoulder|leg|arm|ankle|wrist|hip)|"
    r"doosra|doosri)\b",
    re.IGNORECASE,
)

_LATE_NEGATION_ONLY_RE = re.compile(
    r"\b(?:not\s+anymore|doesn't\s+hurt\s+anymore|does\s+not\s+hurt\s+anymore|"
    r"no\s+longer\s+hurts|went\s+away|gone\s+now|completely\s+gone|"
    r"ab\s+nahi\s+hai|khatam\s+ho\s+gaya)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CorrectionEvent:
    """In-place mutation or retraction applied to a recent rolling segment's finding."""

    kind: Literal["mutate_qualifier", "retract_finding"]
    target_segment_id: str
    canonical: str
    old_body_site: str | None
    new_body_site: str | None
    old_laterality: LateralityValue
    new_laterality: LateralityValue
    corrected_by_segment_id: str


def _extract_explicit_laterality(text: str) -> LateralityValue | None:
    # Ignore negated side in phrases like "not the right, the left" or "seedha nahi ulta"
    cleaned = re.sub(
        r"\bnot\s+(?:the\s+)?(?:right|left)\b",
        "",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"\b(?:right|left|seedha|dahina|baya|ulta)\s+nahi\b",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    for pat in LATERALITY_PATTERNS:
        if re.search(rf"\b{re.escape(pat.phrase)}\b", cleaned, flags=re.IGNORECASE):
            return pat.default_laterality
    return None


def _extract_explicit_body_site(text: str) -> str | None:
    for pat in BODY_SITE_PATTERNS:
        if re.search(rf"\b{re.escape(pat.phrase)}\b", text, flags=re.IGNORECASE):
            return pat.canonical
    return None


def _flip_laterality(lat: LateralityValue) -> LateralityValue:
    if lat == "right":
        return "left"
    if lat == "left":
        return "right"
    return lat


def apply_two_turn_corrections(
    *,
    current_segment_id: str,
    current_text: str,
    current_entities: list[ResolvedEntity],
    recent_segments: tuple[RollingSegment, ...],
    max_lookback_patient_turns: int = 2,
) -> tuple[tuple[RollingSegment, ...], list[ResolvedEntity], list[CorrectionEvent]]:
    """Inspect up to 2 prior patient turns and mutate/retract findings on self-correction."""
    has_correction = bool(_CORRECTION_CUE_RE.search(current_text))
    has_late_neg = bool(_LATE_NEGATION_ONLY_RE.search(current_text))
    if not has_correction and not has_late_neg:
        return recent_segments, current_entities, []

    # Locate up to `max_lookback_patient_turns` prior patient turns in reverse order
    candidate_indices: list[int] = []
    for idx in range(len(recent_segments) - 1, -1, -1):
        seg = recent_segments[idx]
        if seg.role == "patient":
            candidate_indices.append(idx)
            if len(candidate_indices) >= max_lookback_patient_turns:
                break

    if not candidate_indices:
        return recent_segments, current_entities, []

    new_lat = _extract_explicit_laterality(current_text)
    new_site = _extract_explicit_body_site(current_text)
    is_other_flip = bool(_OTHER_SIDE_FLIP_RE.search(current_text))

    mutable_segments = list(recent_segments)
    events: list[CorrectionEvent] = []
    mutated = False

    for seg_idx in candidate_indices:
        seg = mutable_segments[seg_idx]
        updated_ent_dicts = list(seg.entities)
        for ent_idx in range(len(updated_ent_dicts) - 1, -1, -1):
            prior_ent = ResolvedEntity.from_dict(updated_ent_dicts[ent_idx])
            if not prior_ent.eligible or prior_ent.ctx_status != CtxStatus.AFFIRMED:
                continue

            if has_late_neg and (new_site is None or new_site == prior_ent.body_site):
                retracted = ResolvedEntity(
                    segment_id=prior_ent.segment_id,
                    char_start=prior_ent.char_start,
                    char_end=prior_ent.char_end,
                    span_text=prior_ent.span_text,
                    label=prior_ent.label,
                    canonical=prior_ent.canonical,
                    body_site=prior_ent.body_site,
                    laterality=prior_ent.laterality,
                    ctx_status=CtxStatus.NEGATED,
                    experiencer=prior_ent.experiencer,
                    eligible=False,
                    resolved_by_segment_id=current_segment_id,
                )
                updated_ent_dicts[ent_idx] = retracted.to_dict()
                events.append(
                    CorrectionEvent(
                        kind="retract_finding",
                        target_segment_id=seg.segment_id,
                        canonical=prior_ent.canonical,
                        old_body_site=prior_ent.body_site,
                        new_body_site=prior_ent.body_site,
                        old_laterality=prior_ent.laterality,
                        new_laterality=prior_ent.laterality,
                        corrected_by_segment_id=current_segment_id,
                    )
                )
                mutated = True
                break

            resolved_lat = (
                new_lat
                if new_lat is not None
                else (
                    _flip_laterality(prior_ent.laterality)
                    if is_other_flip
                    else prior_ent.laterality
                )
            )
            resolved_site = new_site if new_site is not None else prior_ent.body_site

            if resolved_lat != prior_ent.laterality or resolved_site != prior_ent.body_site:
                morphed = ResolvedEntity(
                    segment_id=prior_ent.segment_id,
                    char_start=prior_ent.char_start,
                    char_end=prior_ent.char_end,
                    span_text=prior_ent.span_text,
                    label=prior_ent.label,
                    canonical=prior_ent.canonical,
                    body_site=resolved_site,
                    laterality=resolved_lat,
                    ctx_status=prior_ent.ctx_status,
                    experiencer=prior_ent.experiencer,
                    eligible=True,
                    resolved_by_segment_id=current_segment_id,
                )
                updated_ent_dicts[ent_idx] = morphed.to_dict()
                events.append(
                    CorrectionEvent(
                        kind="mutate_qualifier",
                        target_segment_id=seg.segment_id,
                        canonical=prior_ent.canonical,
                        old_body_site=prior_ent.body_site,
                        new_body_site=resolved_site,
                        old_laterality=prior_ent.laterality,
                        new_laterality=resolved_lat,
                        corrected_by_segment_id=current_segment_id,
                    )
                )
                # Suppress duplicate fragmentary entity in the repair turn itself if same canonical
                current_entities = [
                    ce
                    for ce in current_entities
                    if not (
                        ce.canonical == prior_ent.canonical
                        and ce.body_site == resolved_site
                        and ce.laterality == resolved_lat
                    )
                ]
                mutated = True
                break

        if mutated:
            mutable_segments[seg_idx] = RollingSegment(
                segment_id=seg.segment_id,
                seq=seg.seq,
                speaker=seg.speaker,
                role=seg.role,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                text_redacted=seg.text_redacted,
                entities=updated_ent_dicts,
            )
            break

    return tuple(mutable_segments), current_entities, events

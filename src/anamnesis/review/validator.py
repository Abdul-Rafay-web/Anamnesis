"""Deterministic Hallucination Cage for post-visit LLM coding review.

Why generative LLMs must NEVER emit unconstrained medical codes (Soroush et al., NEJM AI 2024):
  1. Generative models frequently fabricate plausible-looking ICD-10-CM/CPT codes (`M25.5699`)
     or select codes outside the clinic's billable scope.
  2. Generative models often paraphrase or stitch together non-adjacent words to justify a code,
     or ignore negations (`"no numbness"` -> proposing neuropathy!).

Our 4-Wall Deterministic Hallucination Cage (`validate_llm_review_findings`):
  - Wall 1 (Closed Candidate Pool): `(code_system, code)` MUST be in `allowed_candidates`
    from the session, and MUST NOT be in `already_decided_codes` (`accepted`/`declined`).
  - Wall 2 (Segment Integrity): `evidence_segment_id` MUST exist in the redacted transcript.
  - Wall 3 (Normalized Verbatim Substring Quote): `evidence_quote` (min 4 chars) MUST match a
    contiguous substring of `segment.text_redacted` (allowing only case/whitespace folding while
    recovering exact `[char_start, char_end)` character offsets in the original segment!).
    Ellipses (`"..."` / `"…"`) or spliced non-contiguous quotes are strictly rejected.
  - Wall 4 (ConText Polarity Guard): If the matched `[char_start, char_end)` overlaps any entity
    in that segment marked negated, historical, hypothetical, queried, or `eligible=False`,
    the proposal is rejected!
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from anamnesis.domain.enums import CodeSystem, CtxStatus

MIN_QUOTE_CHARS = 4


@dataclass(frozen=True, slots=True)
class AllowedCandidateCode:
    """A candidate code retrieved during the live session that the LLM judge may choose from."""

    code_system: CodeSystem
    code: str
    label: str
    max_calibrated_prob: float


@dataclass(frozen=True, slots=True)
class RedactedSegmentView:
    """PHI-redacted final transcript segment exposed to the post-visit reviewer."""

    segment_id: UUID
    seq: int
    speaker_role: str
    start_ms: int
    end_ms: int
    text_redacted: str


@dataclass(frozen=True, slots=True)
class SpanPolarityView:
    """Extracted entity polarity span used by Wall 4 to block negated/family-history quotes."""

    segment_id: UUID
    char_start: int
    char_end: int
    ctx_status: CtxStatus
    eligible: bool


@dataclass(frozen=True, slots=True)
class RawLlmReviewItem:
    """Untrusted raw finding proposed by an LLM review backend."""

    code_system: CodeSystem
    code: str
    evidence_segment_id: UUID
    evidence_quote: str
    confidence: float = 0.70
    rationale: str = ""


@dataclass(frozen=True, slots=True)
class CagedReviewFinding:
    """Verified finding that passed all 4 walls of the deterministic Hallucination Cage."""

    code_system: CodeSystem
    code: str
    label: str
    evidence_segment_id: UUID
    evidence_start: int
    evidence_end: int
    evidence_quote: str
    confidence: float
    rationale: str


@dataclass(frozen=True, slots=True)
class RejectedReviewItem:
    """Audit record for an LLM proposal blocked by the Hallucination Cage."""

    code_system: CodeSystem
    code: str
    evidence_segment_id: UUID
    evidence_quote: str
    reason: str


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Complete deterministic output of the Hallucination Cage."""

    accepted: tuple[CagedReviewFinding, ...]
    rejected: tuple[RejectedReviewItem, ...]


def _fold_with_index_map(text: str) -> tuple[str, list[int]]:
    """Fold case and runs of whitespace while tracking original character indices.

    Returns `(folded_string, orig_index_per_folded_char)`.
    """
    folded_chars: list[str] = []
    index_map: list[int] = []
    in_space = False

    for orig_idx, ch in enumerate(text):
        if ch.isspace():
            if folded_chars and not in_space:
                folded_chars.append(" ")
                index_map.append(orig_idx)
                in_space = True
        else:
            folded_chars.append(ch.lower())
            index_map.append(orig_idx)
            in_space = False

    if folded_chars and folded_chars[-1] == " ":
        folded_chars.pop()
        index_map.pop()

    return "".join(folded_chars), index_map


def find_verbatim_quote_span(
    segment_text: str, candidate_quote: str
) -> tuple[int, int, str] | None:
    """Locate `candidate_quote` as a contiguous substring inside `segment_text`.

    Rejects quotes containing ellipses (`...` or `\u2026`) or quotes shorter than 4 chars.
    Returns `(char_start, char_end, exact_original_substring)` or `None`.
    """
    cleaned = candidate_quote.strip().strip("\"'")
    if len(cleaned) < MIN_QUOTE_CHARS:
        return None
    if "..." in cleaned or "\u2026" in cleaned:
        return None

    # Fast path: exact case-insensitive substring
    lower_seg = segment_text.lower()
    lower_quote = cleaned.lower()
    direct_idx = lower_seg.find(lower_quote)
    if direct_idx != -1:
        end_idx = direct_idx + len(cleaned)
        return direct_idx, end_idx, segment_text[direct_idx:end_idx]

    # Whitespace-folded path with exact character index recovery
    folded_seg, seg_map = _fold_with_index_map(segment_text)
    folded_quote, _ = _fold_with_index_map(cleaned)
    if len(folded_quote) < MIN_QUOTE_CHARS:
        return None

    folded_pos = folded_seg.find(folded_quote)
    if folded_pos == -1:
        return None

    orig_start = seg_map[folded_pos]
    orig_end = seg_map[folded_pos + len(folded_quote) - 1] + 1
    return orig_start, orig_end, segment_text[orig_start:orig_end]


def _overlaps_ineligible_span(
    segment_id: UUID,
    char_start: int,
    char_end: int,
    polarity_spans: list[SpanPolarityView] | tuple[SpanPolarityView, ...],
) -> bool:
    """Return True if `[char_start, char_end)` overlaps any non-affirmed or ineligible entity."""
    for sp in polarity_spans:
        if sp.segment_id != segment_id:
            continue
        if max(char_start, sp.char_start) < min(char_end, sp.char_end):
            if not sp.eligible or sp.ctx_status != CtxStatus.AFFIRMED:
                return True
    return False


def validate_llm_review_findings(
    raw_items: list[RawLlmReviewItem] | tuple[RawLlmReviewItem, ...],
    *,
    allowed_candidates: dict[tuple[CodeSystem, str], AllowedCandidateCode],
    already_decided_codes: set[tuple[CodeSystem, str]] | frozenset[tuple[CodeSystem, str]],
    segments_by_id: dict[UUID, RedactedSegmentView],
    polarity_spans: list[SpanPolarityView] | tuple[SpanPolarityView, ...] = (),
) -> ValidationReport:
    """Enforce the 4-Wall Deterministic Hallucination Cage on untrusted LLM outputs."""
    accepted: list[CagedReviewFinding] = []
    rejected: list[RejectedReviewItem] = []
    seen_codes: set[tuple[CodeSystem, str]] = set()

    for item in raw_items:
        key = (item.code_system, item.code.strip().upper())

        # Wall 1A: Never nag on codes the clinician already accepted or declined
        if key in already_decided_codes:
            rejected.append(
                RejectedReviewItem(
                    code_system=item.code_system,
                    code=key[1],
                    evidence_segment_id=item.evidence_segment_id,
                    evidence_quote=item.evidence_quote,
                    reason="code_already_decided_by_clinician",
                )
            )
            continue

        # Wall 1B: Closed candidate pool check
        allowed = allowed_candidates.get(key)
        if allowed is None:
            rejected.append(
                RejectedReviewItem(
                    code_system=item.code_system,
                    code=key[1],
                    evidence_segment_id=item.evidence_segment_id,
                    evidence_quote=item.evidence_quote,
                    reason="code_not_in_session_candidates",
                )
            )
            continue

        if key in seen_codes:
            rejected.append(
                RejectedReviewItem(
                    code_system=item.code_system,
                    code=key[1],
                    evidence_segment_id=item.evidence_segment_id,
                    evidence_quote=item.evidence_quote,
                    reason="duplicate_code_in_review_batch",
                )
            )
            continue

        # Wall 2: Segment existence check
        seg = segments_by_id.get(item.evidence_segment_id)
        if seg is None:
            rejected.append(
                RejectedReviewItem(
                    code_system=item.code_system,
                    code=key[1],
                    evidence_segment_id=item.evidence_segment_id,
                    evidence_quote=item.evidence_quote,
                    reason="segment_not_in_session",
                )
            )
            continue

        # Wall 3: Contiguous verbatim substring quote check
        span_match = find_verbatim_quote_span(seg.text_redacted, item.evidence_quote)
        if span_match is None:
            rejected.append(
                RejectedReviewItem(
                    code_system=item.code_system,
                    code=key[1],
                    evidence_segment_id=item.evidence_segment_id,
                    evidence_quote=item.evidence_quote,
                    reason="quote_not_verbatim_in_segment",
                )
            )
            continue

        char_start, char_end, exact_quote = span_match

        # Wall 4: ConText negation / family-history / ineligibility check
        if _overlaps_ineligible_span(seg.segment_id, char_start, char_end, polarity_spans):
            rejected.append(
                RejectedReviewItem(
                    code_system=item.code_system,
                    code=key[1],
                    evidence_segment_id=item.evidence_segment_id,
                    evidence_quote=item.evidence_quote,
                    reason="span_negated_or_ineligible",
                )
            )
            continue

        clamped_conf = round(max(0.05, min(0.99, float(item.confidence))), 4)
        seen_codes.add(key)
        accepted.append(
            CagedReviewFinding(
                code_system=item.code_system,
                code=key[1],
                label=allowed.label,
                evidence_segment_id=seg.segment_id,
                evidence_start=char_start,
                evidence_end=char_end,
                evidence_quote=exact_quote,
                confidence=clamped_conf,
                rationale=item.rationale.strip() or "Verified post-visit candidate review",
            )
        )

    return ValidationReport(accepted=tuple(accepted), rejected=tuple(rejected))

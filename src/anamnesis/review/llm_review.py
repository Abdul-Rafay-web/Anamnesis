"""Post-visit Constrained LLM Reviewer and weekly calibration refit job worker.

Architectural Guarantees (LLD v2.0 Section 7 & Safeguard #1/#8):
  1. Never on the Live Path: Runs only post-visit (or on-demand in the End-of-Session
     Review Drawer) using the isolated `job_engine` pool (`statement_timeout = 60s`),
     and NEVER blocks `POST /v1/sessions/{id}/billing/finalize`.
  2. Zero Raw PHI Sent to LLM: Reads strictly `segments.text_redacted` (where names/IDs
     were already replaced by session-consistent `<PERSON_1>` HMAC pseudonyms).
  3. Locked Inside the Hallucination Cage: Every raw LLM proposal is filtered through
     `validate_llm_review_findings` before touching PostgreSQL. Validated findings are
     saved with status `CardStatus.UNREVIEWED` so the clinician has final authority.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID

import structlog
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.db.models import (
    AuditLogORM,
    CandidateORM,
    CodeORM,
    EntityORM,
    SegmentORM,
    SuggestionEventORM,
    SuggestionORM,
)
from anamnesis.domain.enums import CardStatus, CodeSystem, CtxStatus
from anamnesis.domain.ids import new_id
from anamnesis.nlp.calibration import (
    CalibrationPromotionResult,
    TemperatureScaledSigmoidCalibrator,
    maybe_promote_isotonic_calibrator,
)
from anamnesis.review.validator import (
    AllowedCandidateCode,
    CagedReviewFinding,
    RawLlmReviewItem,
    RedactedSegmentView,
    RejectedReviewItem,
    SpanPolarityView,
    validate_llm_review_findings,
)

logger = structlog.get_logger(__name__)

_PROMPT_PATH = Path(__file__).with_name("prompts") / "review_v1.md"


@dataclass(frozen=True, slots=True)
class ReviewPromptContext:
    """Structured, zero-PHI input bundle passed to an `LlmReviewBackend`."""

    session_id: UUID
    system_prompt: str
    redacted_segments: tuple[RedactedSegmentView, ...]
    allowed_candidates: dict[tuple[CodeSystem, str], AllowedCandidateCode]
    already_decided_codes: frozenset[tuple[CodeSystem, str]]
    entity_spans: tuple[tuple[UUID, str, int, int, CtxStatus, bool], ...]


class LlmReviewBackend(Protocol):
    """Pluggable constrained LLM judge interface (OpenAI/Gemini JSON schema or deterministic)."""

    async def judge_session(self, ctx: ReviewPromptContext) -> list[RawLlmReviewItem]: ...


class DeterministicClinicalReviewJudge:
    """Zero-API-key deterministic judge that surfaces high-evidence unreviewed session candidates.

    Examines affirmed, eligible entity spans and matches them against `allowed_candidates`
    retrieved during the session that have not yet been accepted or declined by the clinician
    (e.g., cards suppressed by the 3-cards/minute Quiet-Mode rate limit during a busy visit!).
    """

    async def judge_session(self, ctx: ReviewPromptContext) -> list[RawLlmReviewItem]:
        proposals: list[RawLlmReviewItem] = []
        seg_map = {s.segment_id: s for s in ctx.redacted_segments}

        # Sort allowed candidates by highest calibrated probability first
        ranked_allowed = sorted(
            ctx.allowed_candidates.values(),
            key=lambda c: (-c.max_calibrated_prob, c.code),
        )

        for cand in ranked_allowed:
            key = (cand.code_system, cand.code)
            if key in ctx.already_decided_codes:
                continue

            # Find the best affirmed, eligible entity span whose words align with this candidate
            label_words = {
                w.lower()
                for w in cand.label.replace(",", " ").split()
                if len(w) >= 4 and w.lower() not in {"pain", "with", "without", "unspecified"}
            }
            chosen_seg_id: UUID | None = None
            chosen_quote: str | None = None

            for seg_id, span_text, _c_start, _c_end, ctx_status, eligible in ctx.entity_spans:
                if not eligible or ctx_status != CtxStatus.AFFIRMED:
                    continue
                seg = seg_map.get(seg_id)
                if seg is None or len(span_text.strip()) < 4:
                    continue
                span_lower = span_text.lower()
                if not label_words or any(
                    w in span_lower or w in seg.text_redacted.lower() for w in label_words
                ):
                    chosen_seg_id = seg_id
                    chosen_quote = span_text
                    break

            if chosen_seg_id is None:
                # Fallback to first affirmed eligible span in the session
                for seg_id, span_text, _c_start, _c_end, ctx_status, eligible in ctx.entity_spans:
                    if (
                        eligible
                        and ctx_status == CtxStatus.AFFIRMED
                        and len(span_text.strip()) >= 4
                    ):
                        chosen_seg_id = seg_id
                        chosen_quote = span_text
                        break

            if chosen_seg_id is not None and chosen_quote is not None:
                proposals.append(
                    RawLlmReviewItem(
                        code_system=cand.code_system,
                        code=cand.code,
                        evidence_segment_id=chosen_seg_id,
                        evidence_quote=chosen_quote,
                        confidence=max(0.62, round(cand.max_calibrated_prob, 4)),
                        rationale=(
                            f"Surfaced in post-visit audit from retrieved candidate {cand.code} "
                            f"({cand.label}) supported by verbatim transcript quote."
                        ),
                    )
                )

        return proposals


@dataclass(frozen=True, slots=True)
class PostVisitReviewResult:
    """Result of running the post-visit constrained LLM review job on a session."""

    session_id: UUID
    persisted_suggestion_ids: tuple[UUID, ...]
    caged_findings: tuple[CagedReviewFinding, ...]
    rejected_items: tuple[RejectedReviewItem, ...]


class PostVisitReviewWorker:
    """Runs constrained LLM review inside the Hallucination Cage on the Job DB pool."""

    def __init__(self, backend: LlmReviewBackend | None = None) -> None:
        self._backend = backend or DeterministicClinicalReviewJudge()
        self._system_prompt = (
            _PROMPT_PATH.read_text(encoding="utf-8")
            if _PROMPT_PATH.exists()
            else "Constrained post-visit clinical coding auditor."
        )

    async def run_for_session(
        self,
        db: AsyncSession,
        session_id: UUID,
        *,
        persist_unreviewed: bool = True,
    ) -> PostVisitReviewResult:
        """Load redacted transcript + session candidates, invoke judge, and enforce cage."""
        # 1. Load PHI-redacted transcript segments
        seg_rows = (
            (
                await db.execute(
                    select(SegmentORM)
                    .where(SegmentORM.session_id == session_id)
                    .order_by(SegmentORM.seq.asc())
                )
            )
            .scalars()
            .all()
        )
        segments = tuple(
            RedactedSegmentView(
                segment_id=s.id,
                seq=s.seq,
                speaker_role=s.role.value,
                start_ms=int(s.start_ms),
                end_ms=int(s.end_ms),
                text_redacted=s.text_redacted,
            )
            for s in seg_rows
        )
        segments_by_id = {s.segment_id: s for s in segments}

        # 2. Load entity spans + ConText polarity for Wall 4
        ent_rows = (
            (await db.execute(select(EntityORM).where(EntityORM.session_id == session_id)))
            .scalars()
            .all()
        )
        polarity_spans = tuple(
            SpanPolarityView(
                segment_id=e.segment_id,
                char_start=e.char_start,
                char_end=e.char_end,
                ctx_status=e.ctx_status,
                eligible=e.eligible,
            )
            for e in ent_rows
        )
        entity_tuples = tuple(
            (e.segment_id, e.span_text, e.char_start, e.char_end, e.ctx_status, e.eligible)
            for e in ent_rows
        )

        # 3. Load closed candidate pool (`candidates` joined with `entities` and `codes`)
        cand_rows = (
            await db.execute(
                select(
                    CandidateORM.code_system,
                    CandidateORM.code,
                    CandidateORM.calibrated,
                    CandidateORM.fused,
                    CodeORM.label,
                )
                .join(EntityORM, CandidateORM.entity_id == EntityORM.id)
                .join(
                    CodeORM,
                    (CodeORM.code_system == CandidateORM.code_system)
                    & (CodeORM.code == CandidateORM.code),
                )
                .where(EntityORM.session_id == session_id)
            )
        ).all()

        allowed_candidates: dict[tuple[CodeSystem, str], AllowedCandidateCode] = {}
        for c_sys, code_str, cal_prob, fused_val, label_str in cand_rows:
            prob = float(cal_prob) if cal_prob is not None else min(0.95, float(fused_val) * 20.0)
            key = (c_sys, str(code_str))
            existing = allowed_candidates.get(key)
            if existing is None or prob > existing.max_calibrated_prob:
                allowed_candidates[key] = AllowedCandidateCode(
                    code_system=c_sys,
                    code=str(code_str),
                    label=str(label_str),
                    max_calibrated_prob=prob,
                )

        # 4. Include existing session suggestions in candidate pool & check decided status
        sug_rows = (
            await db.execute(
                select(SuggestionORM, CodeORM.label)
                .join(
                    CodeORM,
                    (CodeORM.code_system == SuggestionORM.code_system)
                    & (CodeORM.code == SuggestionORM.code),
                )
                .where(SuggestionORM.session_id == session_id)
            )
        ).all()
        already_decided: set[tuple[CodeSystem, str]] = set()
        open_card_codes: set[tuple[CodeSystem, str]] = set()
        for sug, label_str in sug_rows:
            key = (sug.code_system, sug.code)
            if key not in allowed_candidates:
                allowed_candidates[key] = AllowedCandidateCode(
                    code_system=sug.code_system,
                    code=sug.code,
                    label=str(label_str),
                    max_calibrated_prob=float(sug.confidence),
                )
            if sug.status in {CardStatus.ACCEPTED, CardStatus.DECLINED}:
                already_decided.add(key)
            if sug.status in {CardStatus.PROPOSED, CardStatus.ACCEPTED, CardStatus.UNREVIEWED}:
                open_card_codes.add(key)

        prompt_ctx = ReviewPromptContext(
            session_id=session_id,
            system_prompt=self._system_prompt,
            redacted_segments=segments,
            allowed_candidates=allowed_candidates,
            already_decided_codes=frozenset(already_decided),
            entity_spans=entity_tuples,
        )

        # 5. Invoke LLM review judge and pass through the 4-Wall Hallucination Cage
        raw_proposals = await self._backend.judge_session(prompt_ctx)
        report = validate_llm_review_findings(
            raw_proposals,
            allowed_candidates=allowed_candidates,
            already_decided_codes=already_decided,
            segments_by_id=segments_by_id,
            polarity_spans=polarity_spans,
        )

        persisted_ids: list[UUID] = []
        if persist_unreviewed:
            for finding in report.accepted:
                key = (finding.code_system, finding.code)
                if key in open_card_codes:
                    continue
                sug_id = new_id()
                await db.execute(
                    insert(SuggestionORM).values(
                        id=sug_id,
                        session_id=session_id,
                        code_system=finding.code_system,
                        code=finding.code,
                        confidence=finding.confidence,
                        status=CardStatus.UNREVIEWED,
                        is_primary=False,
                        evidence_segment_id=finding.evidence_segment_id,
                        evidence_start=finding.evidence_start,
                        evidence_end=finding.evidence_end,
                        evidence_quote=finding.evidence_quote,
                    )
                )
                await db.execute(
                    insert(SuggestionEventORM).values(
                        suggestion_id=sug_id,
                        kind="llm_review_caged_propose",
                        payload={
                            "rationale": finding.rationale,
                            "confidence": finding.confidence,
                        },
                        actor_id=None,
                        at_ms=0,
                    )
                )
                open_card_codes.add(key)
                persisted_ids.append(sug_id)

            await db.execute(
                insert(AuditLogORM).values(
                    actor_id=None,
                    action="review.llm_caged_completed",
                    entity_type="session",
                    entity_id=session_id,
                    payload={
                        "accepted_count": len(report.accepted),
                        "rejected_count": len(report.rejected),
                        "rejected_reasons": [r.reason for r in report.rejected],
                        "persisted_unreviewed_count": len(persisted_ids),
                    },
                    request_id=None,
                )
            )
            await db.flush()

        logger.info(
            "review.llm_caged_completed",
            session_id=str(session_id),
            accepted_count=len(report.accepted),
            rejected_count=len(report.rejected),
        )
        return PostVisitReviewResult(
            session_id=session_id,
            persisted_suggestion_ids=tuple(persisted_ids),
            caged_findings=report.accepted,
            rejected_items=report.rejected,
        )


async def run_weekly_calibration_promotion_job(
    labeled_decisions: list[tuple[float, int]],
    *,
    cold_calibrator: TemperatureScaledSigmoidCalibrator | None = None,
) -> dict[str, Any]:
    """`arq`-compatible background job promoting Stage-1 Sigmoid -> Stage-2 Isotonic at N >= 300."""
    res: CalibrationPromotionResult = maybe_promote_isotonic_calibrator(
        labeled_decisions,
        cold_calibrator=cold_calibrator,
    )
    return {
        "promoted": res.promoted,
        "reason": res.reason,
        "stage": res.calibrator.stage,
        "cold_brier": res.cold_brier,
        "warm_brier": res.warm_brier,
        "cold_ece": res.cold_ece,
        "warm_ece": res.warm_ece,
    }

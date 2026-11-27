"""End-of-session review drawer, constrained LLM review job, manual recall, & CMS tie swap."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.api.deps import (
    get_audit_repo,
    get_current_user,
    get_job_session,
    get_oltp_session,
    get_session_repo,
    require_roles,
)
from anamnesis.api.routers.billing import BillingPreviewResponse, get_billing_preview
from anamnesis.api.routers.suggestions import (
    SuggestionItemResponse,
    SuggestionStoreProtocol,
    get_suggestion_store,
)
from anamnesis.billing.ledger import ServiceLedgerRepository
from anamnesis.db.models import (
    CodeORM,
    EntityORM,
    SegmentORM,
    SuggestionEventORM,
    SuggestionORM,
)
from anamnesis.db.repositories import AuditRepositoryProtocol, SessionRepositoryProtocol
from anamnesis.domain.enums import CardStatus, CodeSystem, CtxStatus, UserRole
from anamnesis.domain.errors import ForbiddenError, NotFoundError, ValidationError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import AuditEvent, AuthenticatedPrincipal
from anamnesis.observability.context import get_request_id
from anamnesis.observability.metrics import CARDS_TOTAL
from anamnesis.review.llm_review import LlmReviewBackend, PostVisitReviewWorker

router = APIRouter(prefix="/v1/sessions/{session_id}", tags=["review"])


class ContradictionFlagResponse(BaseModel):
    suggestion_id: UUID
    code: str
    contradicting_segment_id: UUID
    contradicting_quote: str
    explanation: str


class CagedFindingResponse(BaseModel):
    code_system: CodeSystem
    code: str
    label: str
    evidence_segment_id: UUID
    evidence_start: int
    evidence_end: int
    evidence_quote: str
    confidence: float
    rationale: str


class RejectedFindingResponse(BaseModel):
    code_system: CodeSystem
    code: str
    evidence_segment_id: UUID
    evidence_quote: str
    reason: str


class EndOfSessionReviewResponse(BaseModel):
    session_id: UUID
    unreviewed_cards: list[SuggestionItemResponse]
    accepted_cards: list[SuggestionItemResponse]
    contradiction_flags: list[ContradictionFlagResponse]
    llm_review_findings: list[CagedFindingResponse]
    caged_rejected_count: int
    billing_preview: BillingPreviewResponse


class RunReviewJobResponse(BaseModel):
    session_id: UUID
    persisted_suggestion_ids: list[UUID]
    caged_findings: list[CagedFindingResponse]
    rejected_items: list[RejectedFindingResponse]


class ManualAddCodeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code_system: CodeSystem = CodeSystem.ICD10CM
    code: str = Field(min_length=3, max_length=16)
    is_primary: bool = False
    evidence_segment_id: UUID | None = None
    evidence_quote: str = Field(default="Clinician manual addition", min_length=3, max_length=256)
    at_ms: int = Field(default=0, ge=0)


class SwapCmsTieRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preferred_tie_codes: list[str] = Field(min_length=1, max_length=8)


class TranscriptSegmentItemResponse(BaseModel):
    segment_id: UUID
    seq: int
    speaker: int
    role: str
    start_ms: int
    end_ms: int
    text_redacted: str
    entities: list[dict[str, Any]]


class SessionTranscriptResponse(BaseModel):
    session_id: UUID
    count: int
    segments: list[TranscriptSegmentItemResponse]


async def _authorize_session(
    session_id: UUID,
    principal: AuthenticatedPrincipal,
    session_repo: SessionRepositoryProtocol,
) -> None:
    sess = await session_repo.get_by_id(session_id)
    if sess is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    if principal.role != UserRole.ADMIN and sess.clinician_id != principal.user_id:
        msg = "You do not have access to this clinical session"
        raise ForbiddenError(msg)


async def _detect_sticky_accept_contradictions(
    db: AsyncSession,
    session_id: UUID,
    accepted_cards: list[SuggestionItemResponse],
) -> list[ContradictionFlagResponse]:
    """Implement LLD Section 7: 'Accepted is sticky. Later contradictions add a check_this flag.'"""
    if not accepted_cards:
        return []

    negated_rows = (
        await db.execute(
            select(
                EntityORM.segment_id,
                EntityORM.span_text,
                CodeORM.code,
                CodeORM.label,
            )
            .outerjoin(
                CodeORM,
                CodeORM.code.in_([c.code for c in accepted_cards]),
            )
            .where(
                EntityORM.session_id == session_id,
                EntityORM.ctx_status == CtxStatus.NEGATED,
            )
        )
    ).all()

    flags: list[ContradictionFlagResponse] = []
    seen_pairs: set[tuple[UUID, UUID]] = set()
    for card in accepted_cards:
        for seg_id, span_text, matched_code, label_text in negated_rows:
            if matched_code != card.code or seg_id == card.evidence_segment_id:
                continue
            label_tokens = {
                w.lower()
                for w in str(label_text).replace(",", " ").split()
                if len(w) >= 4 and w.lower() not in {"pain", "with", "without", "unspecified"}
            }
            span_lower = str(span_text).lower()
            if label_tokens and any(tok in span_lower for tok in label_tokens):
                pair = (card.id, seg_id)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    flags.append(
                        ContradictionFlagResponse(
                            suggestion_id=card.id,
                            code=card.code,
                            contradicting_segment_id=seg_id,
                            contradicting_quote=str(span_text),
                            explanation=(
                                f"Accepted code {card.code} stays sticky, but a negated mention "
                                f"('{span_text}') appeared in another turn — please verify."
                            ),
                        )
                    )
    return flags


@router.get("/transcript", response_model=SessionTranscriptResponse)
async def get_session_transcript(
    session_id: UUID,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> SessionTranscriptResponse:
    """Return final PHI-redacted transcript segments with extracted entities & ConText status."""
    await _authorize_session(session_id, principal, session_repo)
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
    ent_rows = (
        (
            await db.execute(
                select(EntityORM)
                .where(EntityORM.session_id == session_id)
                .order_by(EntityORM.char_start.asc())
            )
        )
        .scalars()
        .all()
    )
    ents_by_seg: dict[UUID, list[dict[str, Any]]] = {}
    for e in ent_rows:
        ents_by_seg.setdefault(e.segment_id, []).append(
            {
                "id": str(e.id),
                "span_text": e.span_text,
                "entity_type": e.entity_type,
                "char_start": e.char_start,
                "char_end": e.char_end,
                "ctx_status": e.ctx_status.value,
                "eligible": e.eligible,
                "cui": e.cui,
            }
        )

    items = [
        TranscriptSegmentItemResponse(
            segment_id=s.id,
            seq=s.seq,
            speaker=s.speaker,
            role=s.role.value,
            start_ms=int(s.start_ms),
            end_ms=int(s.end_ms),
            text_redacted=s.text_redacted,
            entities=ents_by_seg.get(s.id, []),
        )
        for s in seg_rows
    ]
    return SessionTranscriptResponse(session_id=session_id, count=len(items), segments=items)


@router.post("/review/run", response_model=RunReviewJobResponse)
async def run_constrained_llm_review(
    session_id: UUID,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.CODER, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    job_db: Annotated[AsyncSession, Depends(get_job_session)],
) -> RunReviewJobResponse:
    """Execute the post-visit Constrained LLM Reviewer on the isolated `job_engine` pool."""
    await _authorize_session(session_id, principal, session_repo)
    backend: LlmReviewBackend | None = None
    worker = PostVisitReviewWorker(backend=backend)
    res = await worker.run_for_session(job_db, session_id, persist_unreviewed=True)
    return RunReviewJobResponse(
        session_id=session_id,
        persisted_suggestion_ids=list(res.persisted_suggestion_ids),
        caged_findings=[
            CagedFindingResponse(
                code_system=f.code_system,
                code=f.code,
                label=f.label,
                evidence_segment_id=f.evidence_segment_id,
                evidence_start=f.evidence_start,
                evidence_end=f.evidence_end,
                evidence_quote=f.evidence_quote,
                confidence=f.confidence,
                rationale=f.rationale,
            )
            for f in res.caged_findings
        ],
        rejected_items=[
            RejectedFindingResponse(
                code_system=r.code_system,
                code=r.code,
                evidence_segment_id=r.evidence_segment_id,
                evidence_quote=r.evidence_quote,
                reason=r.reason,
            )
            for r in res.rejected_items
        ],
    )


@router.get("/review", response_model=EndOfSessionReviewResponse)
async def get_end_of_session_review(
    session_id: UUID,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    suggestion_store: Annotated[SuggestionStoreProtocol, Depends(get_suggestion_store)],
    oltp_db: Annotated[AsyncSession, Depends(get_oltp_session)],
    job_db: Annotated[AsyncSession, Depends(get_job_session)],
) -> EndOfSessionReviewResponse:
    """Assemble the complete End-of-Session Review Drawer payload."""
    await _authorize_session(session_id, principal, session_repo)

    worker = PostVisitReviewWorker()
    review_res = await worker.run_for_session(job_db, session_id, persist_unreviewed=True)
    await job_db.commit()

    all_suggestions = await suggestion_store.list_for_session(session_id)
    unreviewed = [
        s for s in all_suggestions if s.status in {CardStatus.PROPOSED, CardStatus.UNREVIEWED}
    ]
    accepted = [s for s in all_suggestions if s.status == CardStatus.ACCEPTED]
    contradictions = await _detect_sticky_accept_contradictions(oltp_db, session_id, accepted)

    ledger = ServiceLedgerRepository(oltp_db)
    preview = await get_billing_preview(
        session_id=session_id,
        principal=principal,
        session_repo=session_repo,
        ledger=ledger,
        as_of_ms=None,
    )

    return EndOfSessionReviewResponse(
        session_id=session_id,
        unreviewed_cards=unreviewed,
        accepted_cards=accepted,
        contradiction_flags=contradictions,
        llm_review_findings=[
            CagedFindingResponse(
                code_system=f.code_system,
                code=f.code,
                label=f.label,
                evidence_segment_id=f.evidence_segment_id,
                evidence_start=f.evidence_start,
                evidence_end=f.evidence_end,
                evidence_quote=f.evidence_quote,
                confidence=f.confidence,
                rationale=f.rationale,
            )
            for f in review_res.caged_findings
        ],
        caged_rejected_count=len(review_res.rejected_items),
        billing_preview=preview,
    )


@router.post(
    "/codes",
    response_model=SuggestionItemResponse,
    status_code=status.HTTP_201_CREATED,
)
async def add_manual_code_recall_signal(
    session_id: UUID,
    payload: ManualAddCodeRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.CODER, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> SuggestionItemResponse:
    """Manually add a missed diagnosis/CPT code and record a recall signal for model training."""
    await _authorize_session(session_id, principal, session_repo)
    norm_code = payload.code.strip().upper()

    code_row = await db.get(CodeORM, (payload.code_system, norm_code))
    if code_row is None:
        msg = f"Code {norm_code} ({payload.code_system.value}) not found in catalog"
        raise NotFoundError(msg)
    if not code_row.is_billable:
        msg = f"Code {norm_code} is a non-billable header code"
        raise ValidationError(msg)

    # Resolve an evidence segment from the session
    ev_seg_id = payload.evidence_segment_id
    if ev_seg_id is None:
        first_seg = (
            await db.execute(
                select(SegmentORM.id)
                .where(SegmentORM.session_id == session_id)
                .order_by(SegmentORM.seq.asc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if first_seg is None:
            msg = "Session requires at least one transcript segment to attach code evidence"
            raise ValidationError(msg)
        ev_seg_id = first_seg

    if payload.is_primary:
        await db.execute(
            update(SuggestionORM)
            .where(
                SuggestionORM.session_id == session_id,
                SuggestionORM.is_primary.is_(True),
            )
            .values(is_primary=False)
        )

    existing = (
        (
            await db.execute(
                select(SuggestionORM).where(
                    SuggestionORM.session_id == session_id,
                    SuggestionORM.code_system == payload.code_system,
                    SuggestionORM.code == norm_code,
                    SuggestionORM.status.in_([CardStatus.PROPOSED, CardStatus.ACCEPTED]),
                )
            )
        )
        .scalars()
        .first()
    )

    quote_str = payload.evidence_quote.strip()
    if existing is not None:
        existing.status = CardStatus.ACCEPTED
        existing.is_primary = payload.is_primary
        sug_id = existing.id
        ev_start = existing.evidence_start
        ev_end = existing.evidence_end
        quote_str = existing.evidence_quote
        conf = float(existing.confidence)
    else:
        sug_id = new_id()
        ev_start = 0
        ev_end = len(quote_str)
        conf = 1.0
        await db.execute(
            insert(SuggestionORM).values(
                id=sug_id,
                session_id=session_id,
                code_system=payload.code_system,
                code=norm_code,
                confidence=conf,
                status=CardStatus.ACCEPTED,
                is_primary=payload.is_primary,
                evidence_segment_id=ev_seg_id,
                evidence_start=ev_start,
                evidence_end=ev_end,
                evidence_quote=quote_str,
            )
        )

    await db.execute(
        insert(SuggestionEventORM).values(
            suggestion_id=sug_id,
            kind="manual_recall_signal",
            payload={"code": norm_code, "is_primary": payload.is_primary},
            actor_id=principal.user_id,
            at_ms=payload.at_ms,
        )
    )
    await db.flush()
    CARDS_TOTAL.labels(action="manual_add").inc()

    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="suggestion.manual_recall_add",
            entity_type="suggestion",
            entity_id=sug_id,
            payload={"code": norm_code, "is_primary": payload.is_primary},
            request_id=get_request_id(),
        )
    )

    return SuggestionItemResponse(
        id=sug_id,
        session_id=session_id,
        code_system=payload.code_system,
        code=norm_code,
        confidence=conf,
        status=CardStatus.ACCEPTED,
        is_primary=payload.is_primary,
        evidence_segment_id=ev_seg_id,
        evidence_start=ev_start,
        evidence_end=ev_end,
        evidence_quote=quote_str,
    )


@router.post("/billing/swap-tie", response_model=BillingPreviewResponse)
async def swap_cms_remainder_tie_breaker(
    session_id: UUID,
    payload: SwapCmsTieRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> BillingPreviewResponse:
    """1-tap swap of tied Medicare CMS 8-Minute remainder codes (audited in `audit_log`)."""
    await _authorize_session(session_id, principal, session_repo)
    cleaned_codes = [c.strip() for c in payload.preferred_tie_codes if c.strip()]
    if not cleaned_codes:
        msg = "preferred_tie_codes must contain at least one CPT code"
        raise ValidationError(msg)

    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="billing.tie_preference_set",
            entity_type="session",
            entity_id=session_id,
            payload={"preferred_tie_codes": cleaned_codes},
            request_id=get_request_id(),
        )
    )
    await db.flush()

    ledger = ServiceLedgerRepository(db)
    return await get_billing_preview(
        session_id=session_id,
        principal=principal,
        session_repo=session_repo,
        ledger=ledger,
        as_of_ms=None,
    )

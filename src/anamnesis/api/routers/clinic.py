"""Clinic workspace bootstrap, patient provisioning, pause/resume, live NLP bridge, & audit log."""

from __future__ import annotations

import hashlib
import io
import wave
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

import httpx
from fastapi import APIRouter, Depends, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.api.deps import (
    get_audit_repo,
    get_current_user,
    get_envelope_cipher,
    get_oltp_session,
    get_redis_client,
    get_session_repo,
    require_roles,
)
from anamnesis.billing.ledger import ServiceLedgerRepository
from anamnesis.db.models import (
    AuditLogORM,
    CandidateORM,
    CodeORM,
    CodeSetORM,
    EntityORM,
    PatientORM,
    PayerORM,
    SegmentORM,
    SessionORM,
    SessionPauseORM,
    SuggestionEventORM,
    SuggestionORM,
)
from anamnesis.db.repositories import AuditRepositoryProtocol, SessionRepositoryProtocol
from anamnesis.domain.enums import (
    CardStatus,
    CodeSystem,
    SessionStatus,
    SpeakerRole,
    UserRole,
)
from anamnesis.domain.errors import ConflictError, ForbiddenError, NotFoundError, ValidationError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import AuditEvent, AuthenticatedPrincipal
from anamnesis.nlp.calibration import TemperatureScaledSigmoidCalibrator
from anamnesis.nlp.emit import (
    CandidateProposal,
    EmitAction,
    StabilityHoldHeap,
    decide_card_action,
)
from anamnesis.nlp.hierarchy import prune_hierarchy_and_laterality
from anamnesis.nlp.link import ConceptLinker, TwoTierEmbeddingCache
from anamnesis.nlp.ner import FastClinicalNERExtractor
from anamnesis.nlp.pipeline import run_phase4_turn_sync
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.nlp.rerank import BatchedCrossEncoderReranker
from anamnesis.nlp.retrieve import PostgresHybridRetriever
from anamnesis.nlp.services import detect_clinician_service_boundary
from anamnesis.observability.context import get_request_id
from anamnesis.review.soap_generator import (
    estimate_billing_line_dollars,
    generate_clinical_soap_note,
)
from anamnesis.security.crypto import EnvelopeCipher
from anamnesis.streaming.consumer import HydratedSegment
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.session_state import SessionStateSnapshot

router = APIRouter(tags=["clinic"])


class CreatePatientRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    external_ref: str = Field(min_length=2, max_length=64)
    payer_id: UUID | None = None


class UtteranceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: SpeakerRole = SpeakerRole.PATIENT
    text: str = Field(min_length=2, max_length=2000)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)


class PauseActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at_ms: int = Field(ge=0)


class ConfigureDeepgramKeyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_key: str = Field(min_length=8, max_length=256)
    model: str | None = Field(default=None, min_length=3, max_length=64)


def _is_deepgram_configured(request: Request) -> tuple[bool, str]:
    override_key: str | None = getattr(request.app.state, "deepgram_api_key_override", None)
    override_model: str | None = getattr(request.app.state, "deepgram_model_override", None)
    dg_cfg = request.app.state.settings.deepgram
    active_key = (override_key or dg_cfg.api_key.get_secret_value()).strip()
    configured = bool(active_key) and active_key != "dev-placeholder-key"
    return configured, override_model or dg_cfg.model


@router.post("/v1/clinic/deepgram-key")
async def configure_runtime_deepgram_key(
    payload: ConfigureDeepgramKeyRequest,
    request: Request,
    _principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ADMIN)),
    ],
) -> dict[str, Any]:
    """Configure a live Deepgram API key in server memory for immediate Nova-3 Medical streaming."""
    cleaned = payload.api_key.strip()
    request.app.state.deepgram_api_key_override = cleaned
    if payload.model:
        request.app.state.deepgram_model_override = payload.model.strip()
    configured, model_name = _is_deepgram_configured(request)
    return {
        "deepgram_configured": configured,
        "deepgram_model": model_name,
    }


@router.get("/v1/clinic/bootstrap")
async def clinic_bootstrap(
    request: Request,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> dict[str, Any]:
    """Return real PostgreSQL payers, code sets, patients, ASR engine status, and visit queue."""
    payers = (await db.execute(select(PayerORM).order_by(PayerORM.name.asc()))).scalars().all()
    code_sets = (
        (await db.execute(select(CodeSetORM).order_by(CodeSetORM.name.asc()))).scalars().all()
    )
    patients = (
        (await db.execute(select(PatientORM).order_by(PatientORM.created_at.desc()).limit(50)))
        .scalars()
        .all()
    )

    sess_query = select(SessionORM).order_by(SessionORM.id.desc()).limit(30)
    if principal.role != UserRole.ADMIN:
        sess_query = sess_query.where(SessionORM.clinician_id == principal.user_id)
    sessions = (await db.execute(sess_query)).scalars().all()
    dg_configured, dg_model = _is_deepgram_configured(request)

    return {
        "asr_status": {
            "deepgram_configured": dg_configured,
            "deepgram_model": dg_model,
        },
        "principal": {
            "user_id": str(principal.user_id),
            "role": principal.role.value,
            "discipline": principal.discipline.value if principal.discipline else "pt",
        },
        "payers": [
            {
                "id": str(p.id),
                "name": p.name,
                "timed_rule": p.timed_rule.value,
                "minute_policy": p.minute_policy,
            }
            for p in payers
        ],
        "code_sets": [{"id": str(cs.id), "name": cs.name} for cs in code_sets],
        "patients": [
            {
                "id": str(pt.id),
                "external_ref": pt.external_ref,
                "payer_id": str(pt.payer_id) if pt.payer_id else None,
            }
            for pt in patients
        ],
        "sessions": [
            {
                "id": str(s.id),
                "patient_id": str(s.patient_id),
                "payer_id": str(s.payer_id) if s.payer_id else None,
                "code_set_id": str(s.code_set_id),
                "discipline": s.discipline.value,
                "status": s.status.value,
                "audio_ms": int(s.audio_ms),
                "consent_at": s.consent_at.isoformat() if s.consent_at else None,
                "started_at": s.started_at.isoformat() if s.started_at else None,
                "finalized_at": s.finalized_at.isoformat() if s.finalized_at else None,
            }
            for s in sessions
        ],
    }


@router.post("/v1/clinic/patients", status_code=status.HTTP_201_CREATED)
async def create_patient(
    payload: CreatePatientRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> dict[str, Any]:
    """Create a minimal patient record (opaque external MRN reference, zero plaintext name)."""
    ext_ref = payload.external_ref.strip().upper()
    existing = (
        await db.execute(select(PatientORM).where(PatientORM.external_ref == ext_ref))
    ).scalar_one_or_none()
    if existing is not None:
        msg = f"Patient reference {ext_ref} already exists"
        raise ConflictError(msg)

    patient_id = new_id()
    await db.execute(
        insert(PatientORM).values(
            id=patient_id,
            external_ref=ext_ref,
            payer_id=payload.payer_id,
        )
    )
    await db.flush()
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="patient.created",
            entity_type="patient",
            entity_id=patient_id,
            payload={"external_ref": ext_ref},
            request_id=get_request_id(),
        )
    )
    return {
        "id": str(patient_id),
        "external_ref": ext_ref,
        "payer_id": str(payload.payer_id) if payload.payer_id else None,
    }


@router.get("/v1/clinic/audit")
async def list_clinic_audit_log(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> dict[str, Any]:
    """Return recent immutable append-only `audit_log` events for the clinic ledger."""
    query = select(AuditLogORM).order_by(AuditLogORM.id.desc()).limit(40)
    if principal.role != UserRole.ADMIN:
        query = query.where(AuditLogORM.actor_id == principal.user_id)
    rows = (await db.execute(query)).scalars().all()
    return {
        "count": len(rows),
        "events": [
            {
                "id": int(r.id),
                "action": r.action,
                "entity_type": r.entity_type,
                "entity_id": str(r.entity_id) if r.entity_id else None,
                "payload": r.payload,
                "request_id": r.request_id,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


async def _get_owned_session_orm(
    db: AsyncSession,
    session_id: UUID,
    principal: AuthenticatedPrincipal,
) -> SessionORM:
    row = await db.get(SessionORM, session_id)
    if row is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    if principal.role != UserRole.ADMIN and row.clinician_id != principal.user_id:
        msg = "You do not have access to this clinical session"
        raise ForbiddenError(msg)
    return row


@router.post("/v1/sessions/{session_id}/pause")
async def pause_clinical_session(
    session_id: UUID,
    payload: PauseActionRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> dict[str, Any]:
    """Record a session pause start timestamp in `session_pauses` and mark status `paused`."""
    sess = await _get_owned_session_orm(db, session_id, principal)
    if sess.consent_at is None or sess.payer_id is None:
        msg = "Consent and payer are required before pausing a live session"
        raise ValidationError(msg)

    pause_id = new_id()
    await db.execute(
        insert(SessionPauseORM).values(
            id=pause_id,
            session_id=session_id,
            start_ms=payload.at_ms,
            end_ms=None,
        )
    )
    sess.status = SessionStatus.PAUSED
    sess.audio_ms = max(int(sess.audio_ms), payload.at_ms)
    await db.flush()
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="session.paused",
            entity_type="session",
            entity_id=session_id,
            payload={"pause_id": str(pause_id), "start_ms": payload.at_ms},
            request_id=get_request_id(),
        )
    )
    return {"pause_id": str(pause_id), "status": "paused", "start_ms": payload.at_ms}


@router.post("/v1/sessions/{session_id}/resume")
async def resume_clinical_session(
    session_id: UUID,
    payload: PauseActionRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> dict[str, Any]:
    """Close any open `session_pauses` row at `at_ms` and return status to `live`."""
    sess = await _get_owned_session_orm(db, session_id, principal)
    open_pauses = (
        (
            await db.execute(
                select(SessionPauseORM).where(
                    SessionPauseORM.session_id == session_id,
                    SessionPauseORM.end_ms.is_(None),
                )
            )
        )
        .scalars()
        .all()
    )
    for op in open_pauses:
        op.end_ms = max(int(op.start_ms) + 1, payload.at_ms)

    sess.status = SessionStatus.LIVE
    sess.audio_ms = max(int(sess.audio_ms), payload.at_ms)
    await db.flush()
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="session.resumed",
            entity_type="session",
            entity_id=session_id,
            payload={"end_ms": payload.at_ms},
            request_id=get_request_id(),
        )
    )
    return {"status": "live", "end_ms": payload.at_ms}


@router.post("/v1/sessions/{session_id}/utterance", status_code=status.HTTP_201_CREATED)
async def ingest_live_utterance_through_nlp(
    session_id: UUID,
    payload: UtteranceRequest,
    request: Request,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    cipher: Annotated[EnvelopeCipher, Depends(get_envelope_cipher)],
    redis: Annotated[Any, Depends(get_redis_client)],
) -> dict[str, Any]:
    """Run a live spoken turn through AES-GCM, Phase 4/5 NLP, & Phase 6 service detection."""
    if payload.end_ms <= payload.start_ms:
        msg = "end_ms must be strictly greater than start_ms"
        raise ValidationError(msg)

    sess = await _get_owned_session_orm(db, session_id, principal)
    if sess.consent_at is None or sess.payer_id is None:
        msg = "Patient recording consent and payer must be recorded before live auscultation"
        raise ValidationError(msg)

    if sess.status == SessionStatus.SCHEDULED:
        # Gracefully close any stale LIVE/PAUSED session for this clinician before going LIVE
        now_utc = datetime.now(UTC)
        await db.execute(
            update(SessionORM)
            .where(
                SessionORM.clinician_id == sess.clinician_id,
                SessionORM.id != session_id,
                SessionORM.status.in_([SessionStatus.LIVE, SessionStatus.PAUSED]),
            )
            .values(status=SessionStatus.ENDED, ended_at=now_utc)
        )
        sess.status = SessionStatus.LIVE
        sess.started_at = now_utc

    dek = (
        cipher.unwrap_dek(bytes(sess.dek_wrapped), session_id=session_id)
        if sess.dek_wrapped is not None
        else hashlib.sha256(b"anamnesis-fallback-dek:" + session_id.bytes).digest()
    )

    max_seq = int(
        (
            await db.execute(
                select(func.coalesce(func.max(SegmentORM.seq), 0)).where(
                    SegmentORM.session_id == session_id
                )
            )
        ).scalar_one()
    )
    next_seq = max_seq + 1
    seg_id = new_id()
    speaker_num = 0 if payload.role == SpeakerRole.CLINICIAN else 1

    text_enc = cipher.encrypt_segment_text(
        payload.text,
        dek=dek,
        session_id=session_id,
        segment_id=seg_id,
    )

    # Load rolling session state from Redis if available so cross-turn PendingQuestions work live!
    state_key = f"anamnesis:ui_state:{session_id}"
    state = SessionStateSnapshot(session_id=str(session_id))
    if redis is not None and hasattr(redis, "get"):
        raw_state = await redis.get(state_key)
        if raw_state:
            decoded_state = (
                raw_state.decode("utf-8") if isinstance(raw_state, bytes) else str(raw_state)
            )
            state = SessionStateSnapshot.from_json(decoded_state)

    redactor = SessionPhiRedactor(redis=redis)
    ner = FastClinicalNERExtractor()
    hydrated = HydratedSegment(
        segment_id=seg_id,
        session_id=session_id,
        seq=next_seq,
        speaker=speaker_num,
        role=payload.role.value,
        start_ms=payload.start_ms,
        end_ms=payload.end_ms,
        text_redacted=payload.text,
    )
    turn_out = run_phase4_turn_sync(
        segment=hydrated,
        state=state,
        session_dek=dek,
        redactor=redactor,
        ner=ner,
        fence_token=next_seq,
        quiet_mode=False,
    )

    await db.execute(
        insert(SegmentORM).values(
            id=seg_id,
            session_id=session_id,
            seq=next_seq,
            speaker=speaker_num,
            role=payload.role,
            start_ms=payload.start_ms,
            end_ms=payload.end_ms,
            text_enc=text_enc,
            text_redacted=turn_out.redacted_text,
            asr_conf=0.98,
        )
    )
    sess.audio_ms = max(int(sess.audio_ms), payload.end_ms)

    # Persist extracted entities (both affirmed and negated/ineligible)
    all_ents = [*turn_out.turn_entities, *turn_out.resolved_pending_entities]
    entity_ids: dict[int, UUID] = {}
    for idx, ent in enumerate(all_ents):
        eid = new_id()
        entity_ids[idx] = eid
        await db.execute(
            insert(EntityORM).values(
                id=eid,
                session_id=session_id,
                segment_id=seg_id,
                char_start=ent.char_start,
                char_end=max(ent.char_start + 1, ent.char_end),
                span_text=ent.span_text,
                entity_type=ent.label,
                ctx_status=ent.ctx_status,
                eligible=ent.eligible,
                cui=None,
            )
        )
    await db.flush()

    # Phase 5: Hybrid pgvector + GIN FTS + RRF + Cross-Encoder + Calibration for eligible findings
    session_factory = request.app.state.oltp_session_factory
    linker = ConceptLinker(cache=TwoTierEmbeddingCache(redis=redis))
    retriever = PostgresHybridRetriever(session_factory)
    executor = InferenceExecutor(max_workers=2)
    reranker = BatchedCrossEncoderReranker(executor)
    calibrator = TemperatureScaledSigmoidCalibrator()
    emit_cfg = request.app.state.settings.emit
    timer_heap = StabilityHoldHeap(hold_ms=0)

    emitted_cards: list[dict[str, Any]] = []
    try:
        for idx, ent in enumerate(all_ents):
            if not ent.eligible:
                continue
            lf = await linker.link_entity(ent, segment_text=turn_out.redacted_text)
            if lf.cui:
                await db.execute(
                    update(EntityORM).where(EntityORM.id == entity_ids[idx]).values(cui=lf.cui)
                )
            retrieved = await retriever.retrieve_candidates(
                lf,
                code_set_id=sess.code_set_id,
                code_system=CodeSystem.ICD10CM,
            )
            if not retrieved:
                continue
            pruned = prune_hierarchy_and_laterality(
                retrieved,
                spoken_laterality=ent.laterality,
            )
            reranked = await reranker.rerank(lf, pruned)
            calibrated = calibrator.calibrate_candidates(reranked)

            # Persist top-5 candidates so Phase 7 Hallucination Cage has the closed pool!
            for rc in calibrated[:5]:
                cand_stmt = (
                    pg_insert(CandidateORM)
                    .values(
                        id=new_id(),
                        entity_id=entity_ids[idx],
                        code_system=rc.candidate.code_system,
                        code=rc.candidate.code,
                        map_hit=rc.candidate.map_hit,
                        lex_rank=rc.candidate.lex_rank,
                        dense_rank=rc.candidate.dense_rank,
                        fused=rc.candidate.fused_score,
                        rerank=rc.rerank_logit,
                        calibrated=rc.calibrated_prob,
                    )
                    .on_conflict_do_nothing()
                )
                await db.execute(cand_stmt)

            top = calibrated[0]
            proposal = CandidateProposal(
                session_id=str(session_id),
                code_system=top.candidate.code_system,
                code=top.candidate.code,
                label=top.candidate.label,
                calibrated_prob=top.calibrated_prob,
                evidence_segment_id=str(seg_id),
                evidence_start=ent.char_start,
                evidence_end=max(ent.char_start + 1, ent.char_end),
                evidence_quote=ent.span_text,
                canonical_concept=ent.canonical,
                body_site=ent.body_site,
                laterality=ent.laterality,
            )
            decision = decide_card_action(
                turn_out.updated_state.active_cards,
                proposal,
                emit_cfg,
                now_ms=payload.end_ms,
            )
            if decision.action in {EmitAction.PROPOSE, EmitAction.UPDATE, EmitAction.SUPERSEDE}:
                timer_heap.push(decision, now_ms=payload.end_ms, fence_token=next_seq)
                existing_card = (
                    await db.execute(
                        select(SuggestionORM).where(
                            SuggestionORM.session_id == session_id,
                            SuggestionORM.code_system == proposal.code_system,
                            SuggestionORM.code == proposal.code,
                            SuggestionORM.status.in_([CardStatus.PROPOSED, CardStatus.ACCEPTED]),
                        )
                    )
                ).scalar_one_or_none()
                if existing_card is None:
                    sug_id = new_id()
                    await db.execute(
                        insert(SuggestionORM).values(
                            id=sug_id,
                            session_id=session_id,
                            code_system=proposal.code_system,
                            code=proposal.code,
                            confidence=proposal.calibrated_prob,
                            status=CardStatus.PROPOSED,
                            is_primary=False,
                            evidence_segment_id=seg_id,
                            evidence_start=proposal.evidence_start,
                            evidence_end=proposal.evidence_end,
                            evidence_quote=proposal.evidence_quote,
                        )
                    )
                    await db.execute(
                        insert(SuggestionEventORM).values(
                            suggestion_id=sug_id,
                            kind="proposed",
                            payload={"confidence": proposal.calibrated_prob},
                            actor_id=None,
                            at_ms=payload.end_ms,
                        )
                    )
                else:
                    sug_id = existing_card.id
                    existing_card.confidence = max(
                        float(existing_card.confidence), proposal.calibrated_prob
                    )
                emitted_cards.append(
                    {
                        "id": str(sug_id),
                        "code": proposal.code,
                        "label": proposal.label,
                        "confidence": proposal.calibrated_prob,
                        "laterality": ent.laterality,
                        "evidence_quote": proposal.evidence_quote,
                    }
                )
    finally:
        executor.shutdown(wait=False)

    # Phase 6: Clinician-turn-gated service boundary detector (patient turns NEVER trigger timers!)
    service_proposals = detect_clinician_service_boundary(
        text=turn_out.redacted_text,
        speaker_role=payload.role,
        discipline=sess.discipline,
        segment_id=str(seg_id),
        segment_start_ms=payload.start_ms,
    )
    first_proposal = service_proposals[0] if service_proposals else None

    if redis is not None and hasattr(redis, "set"):
        await redis.set(state_key, turn_out.updated_state.to_json(), ex=3600)

    await db.flush()
    _ = session_repo  # keep DI symmetry
    return {
        "segment_id": str(seg_id),
        "seq": next_seq,
        "role": payload.role.value,
        "text_redacted": turn_out.redacted_text,
        "entities": [
            {
                "span_text": e.span_text,
                "canonical": e.canonical,
                "ctx_status": e.ctx_status.value,
                "eligible": e.eligible,
                "laterality": e.laterality,
                "body_site": e.body_site,
            }
            for e in all_ents
        ],
        "emitted_cards": emitted_cards,
        "service_proposal": (
            {
                "action": first_proposal.kind,
                "cpt_code": first_proposal.cpt_code,
                "label": first_proposal.label,
                "is_timed": first_proposal.is_timed,
                "backdated_start_ms": first_proposal.timestamp_ms,
                "evidence_quote": first_proposal.evidence_quote,
            }
            if first_proposal is not None
            else None
        ),
    }


class UpdateSegmentRoleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: SpeakerRole


@router.patch("/v1/sessions/{session_id}/segments/{segment_id}/role")
async def update_segment_speaker_role(
    session_id: UUID,
    segment_id: UUID,
    payload: UpdateSegmentRoleRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> dict[str, Any]:
    """Allow the clinician to toggle a spoken turn between Doctor and Patient in 1 tap."""
    await _get_owned_session_orm(db, session_id, principal)
    seg = await db.get(SegmentORM, segment_id)
    if seg is None or seg.session_id != session_id:
        msg = f"Segment {segment_id} not found in session {session_id}"
        raise NotFoundError(msg)
    seg.role = payload.role
    await db.flush()
    return {"segment_id": str(segment_id), "role": seg.role.value}


@router.post("/v1/sessions/{session_id}/segments/{segment_id}/analyze")
async def analyze_persisted_gateway_segment(
    session_id: UUID,
    segment_id: UUID,
    request: Request,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    cipher: Annotated[EnvelopeCipher, Depends(get_envelope_cipher)],
    redis: Annotated[Any, Depends(get_redis_client)],
) -> dict[str, Any]:
    """Run live Phase 4/5/6 NLP on a segment already persisted by the Deepgram Gateway."""
    sess = await _get_owned_session_orm(db, session_id, principal)
    seg = await db.get(SegmentORM, segment_id)
    if seg is None or seg.session_id != session_id:
        msg = f"Segment {segment_id} not found in session {session_id}"
        raise NotFoundError(msg)

    dek = (
        cipher.unwrap_dek(bytes(sess.dek_wrapped), session_id=session_id)
        if sess.dek_wrapped is not None
        else hashlib.sha256(b"anamnesis-fallback-dek:" + session_id.bytes).digest()
    )
    raw_text = cipher.decrypt_segment_text(
        bytes(seg.text_enc),
        dek=dek,
        session_id=session_id,
        segment_id=segment_id,
    )

    state_key = f"anamnesis:ui_state:{session_id}"
    state = SessionStateSnapshot(session_id=str(session_id))
    if redis is not None and hasattr(redis, "get"):
        raw_state = await redis.get(state_key)
        if raw_state:
            decoded_state = (
                raw_state.decode("utf-8") if isinstance(raw_state, bytes) else str(raw_state)
            )
            state = SessionStateSnapshot.from_json(decoded_state)

    redactor = SessionPhiRedactor(redis=redis)
    ner = FastClinicalNERExtractor()
    hydrated = HydratedSegment(
        segment_id=segment_id,
        session_id=session_id,
        seq=int(seg.seq),
        speaker=int(seg.speaker),
        role=seg.role.value,
        start_ms=int(seg.start_ms),
        end_ms=int(seg.end_ms),
        text_redacted=raw_text,
    )
    turn_out = run_phase4_turn_sync(
        segment=hydrated,
        state=state,
        session_dek=dek,
        redactor=redactor,
        ner=ner,
        fence_token=int(seg.seq),
        quiet_mode=False,
    )
    seg.text_redacted = turn_out.redacted_text

    all_ents = [*turn_out.turn_entities, *turn_out.resolved_pending_entities]
    entity_ids: dict[int, UUID] = {}
    for idx, ent in enumerate(all_ents):
        eid = new_id()
        entity_ids[idx] = eid
        await db.execute(
            insert(EntityORM).values(
                id=eid,
                session_id=session_id,
                segment_id=segment_id,
                char_start=ent.char_start,
                char_end=max(ent.char_start + 1, ent.char_end),
                span_text=ent.span_text,
                entity_type=ent.label,
                ctx_status=ent.ctx_status,
                eligible=ent.eligible,
                cui=None,
            )
        )
    await db.flush()

    session_factory = request.app.state.oltp_session_factory
    linker = ConceptLinker(cache=TwoTierEmbeddingCache(redis=redis))
    retriever = PostgresHybridRetriever(session_factory)
    executor = InferenceExecutor(max_workers=2)
    reranker = BatchedCrossEncoderReranker(executor)
    calibrator = TemperatureScaledSigmoidCalibrator()
    emit_cfg = request.app.state.settings.emit

    emitted_cards: list[dict[str, Any]] = []
    try:
        for idx, ent in enumerate(all_ents):
            if not ent.eligible:
                continue
            lf = await linker.link_entity(ent, segment_text=turn_out.redacted_text)
            if lf.cui:
                await db.execute(
                    update(EntityORM).where(EntityORM.id == entity_ids[idx]).values(cui=lf.cui)
                )
            retrieved = await retriever.retrieve_candidates(
                lf,
                code_set_id=sess.code_set_id,
                code_system=CodeSystem.ICD10CM,
            )
            if not retrieved:
                continue
            pruned = prune_hierarchy_and_laterality(
                retrieved,
                spoken_laterality=ent.laterality,
            )
            reranked = await reranker.rerank(lf, pruned)
            calibrated = calibrator.calibrate_candidates(reranked)

            for rc in calibrated[:5]:
                cand_stmt = (
                    pg_insert(CandidateORM)
                    .values(
                        id=new_id(),
                        entity_id=entity_ids[idx],
                        code_system=rc.candidate.code_system,
                        code=rc.candidate.code,
                        map_hit=rc.candidate.map_hit,
                        lex_rank=rc.candidate.lex_rank,
                        dense_rank=rc.candidate.dense_rank,
                        fused=rc.candidate.fused_score,
                        rerank=rc.rerank_logit,
                        calibrated=rc.calibrated_prob,
                    )
                    .on_conflict_do_nothing()
                )
                await db.execute(cand_stmt)

            top = calibrated[0]
            proposal = CandidateProposal(
                session_id=str(session_id),
                code_system=top.candidate.code_system,
                code=top.candidate.code,
                label=top.candidate.label,
                calibrated_prob=top.calibrated_prob,
                evidence_segment_id=str(segment_id),
                evidence_start=ent.char_start,
                evidence_end=max(ent.char_start + 1, ent.char_end),
                evidence_quote=ent.span_text,
                canonical_concept=ent.canonical,
                body_site=ent.body_site,
                laterality=ent.laterality,
            )
            decision = decide_card_action(
                turn_out.updated_state.active_cards,
                proposal,
                emit_cfg,
                now_ms=int(seg.end_ms),
            )
            if decision.action in {EmitAction.PROPOSE, EmitAction.UPDATE, EmitAction.SUPERSEDE}:
                existing_card = (
                    await db.execute(
                        select(SuggestionORM).where(
                            SuggestionORM.session_id == session_id,
                            SuggestionORM.code_system == proposal.code_system,
                            SuggestionORM.code == proposal.code,
                            SuggestionORM.status.in_([CardStatus.PROPOSED, CardStatus.ACCEPTED]),
                        )
                    )
                ).scalar_one_or_none()
                if existing_card is None:
                    sug_id = new_id()
                    await db.execute(
                        insert(SuggestionORM).values(
                            id=sug_id,
                            session_id=session_id,
                            code_system=proposal.code_system,
                            code=proposal.code,
                            confidence=proposal.calibrated_prob,
                            status=CardStatus.PROPOSED,
                            is_primary=False,
                            evidence_segment_id=segment_id,
                            evidence_start=proposal.evidence_start,
                            evidence_end=proposal.evidence_end,
                            evidence_quote=proposal.evidence_quote,
                        )
                    )
                    await db.execute(
                        insert(SuggestionEventORM).values(
                            suggestion_id=sug_id,
                            kind="proposed",
                            payload={"confidence": proposal.calibrated_prob},
                            actor_id=None,
                            at_ms=int(seg.end_ms),
                        )
                    )
                else:
                    sug_id = existing_card.id
                emitted_cards.append(
                    {
                        "id": str(sug_id),
                        "code": proposal.code,
                        "label": proposal.label,
                        "confidence": proposal.calibrated_prob,
                    }
                )
    finally:
        executor.shutdown(wait=False)

    # Never trigger on explicit PATIENT turns; allow UNKNOWN turns (e.g., solo mic before
    # diarization splits 2 voices) when an explicit clinician transition phrase is spoken.
    effective_svc_role = SpeakerRole.CLINICIAN if seg.role == SpeakerRole.UNKNOWN else seg.role
    service_proposals = detect_clinician_service_boundary(
        text=turn_out.redacted_text,
        speaker_role=effective_svc_role,
        discipline=sess.discipline,
        segment_id=str(segment_id),
        segment_start_ms=int(seg.start_ms),
    )
    first_proposal = service_proposals[0] if service_proposals else None
    if redis is not None and hasattr(redis, "set"):
        await redis.set(state_key, turn_out.updated_state.to_json(), ex=3600)
    await db.flush()

    return {
        "segment_id": str(segment_id),
        "text_redacted": turn_out.redacted_text,
        "entities_count": len(all_ents),
        "emitted_cards": emitted_cards,
        "service_proposal": (
            {
                "action": first_proposal.kind,
                "cpt_code": first_proposal.cpt_code,
                "label": first_proposal.label,
                "is_timed": first_proposal.is_timed,
                "backdated_start_ms": first_proposal.timestamp_ms,
                "evidence_quote": first_proposal.evidence_quote,
            }
            if first_proposal is not None
            else None
        ),
    }


class SoapNoteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    as_of_ms: int | None = Field(default=None, ge=0)


@router.post("/v1/sessions/{session_id}/audio-chunk")
async def transcribe_serverless_audio_chunk(
    session_id: UUID,
    request: Request,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    cipher: Annotated[EnvelopeCipher, Depends(get_envelope_cipher)],
    redis: Annotated[Any, Depends(get_redis_client)],
    start_ms: Annotated[int, Query(ge=0)] = 0,
    end_ms: Annotated[int, Query(gt=0)] = 2200,
) -> dict[str, Any]:
    """Serverless-compatible 16 kHz PCM16 audio chunk transcription (for Vercel deployments)."""
    pcm_bytes = await request.body()
    if len(pcm_bytes) < 640:
        return {"transcribed": False, "text": ""}

    dg_configured, dg_model = _is_deepgram_configured(request)
    if not dg_configured:
        return {"transcribed": False, "text": ""}

    override_key: str | None = getattr(request.app.state, "deepgram_api_key_override", None)
    dg_key = (
        override_key or request.app.state.settings.deepgram.api_key.get_secret_value()
    ).strip()

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_bytes)

    async with httpx.AsyncClient(timeout=15.0) as client:
        dg_resp = await client.post(
            "https://api.deepgram.com/v1/listen",
            params={
                "model": dg_model,
                "language": "en",
                "smart_format": "true",
                "diarize": "true",
            },
            headers={
                "Authorization": f"Token {dg_key}",
                "Content-Type": "audio/wav",
            },
            content=wav_buf.getvalue(),
        )
        dg_resp.raise_for_status()
        dg_json = dg_resp.json()

    alt = dg_json.get("results", {}).get("channels", [{}])[0].get("alternatives", [{}])[0]
    transcript_text = str(alt.get("transcript", "")).strip()
    if len(transcript_text) < 2:
        return {"transcribed": False, "text": ""}

    words = alt.get("words") or []
    speaker_idx = int(words[0].get("speaker", 0)) if words else 0
    lower = transcript_text.lower()
    is_clinician_cue = any(
        cue in lower
        for cue in (
            "let's start",
            "let's move",
            "let's switch",
            "any numbness",
            "quad sets",
            "manual therapy",
            "gait training",
        )
    )
    inferred_role = (
        SpeakerRole.CLINICIAN if (is_clinician_cue or speaker_idx == 1) else SpeakerRole.PATIENT
    )

    utt_out = await ingest_live_utterance_through_nlp(
        session_id=session_id,
        payload=UtteranceRequest(
            role=inferred_role,
            text=transcript_text,
            start_ms=start_ms,
            end_ms=max(start_ms + 500, end_ms),
        ),
        request=request,
        principal=principal,
        db=db,
        session_repo=session_repo,
        cipher=cipher,
        redis=redis,
    )
    return {"transcribed": True, **utt_out}


@router.post("/v1/sessions/{session_id}/soap-note")
async def generate_session_soap_and_signoff_summary(
    session_id: UUID,
    payload: SoapNoteRequest,
    request: Request,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> dict[str, Any]:
    """Generate a complete Groq SOAP note + detected diagnoses + itemized billing summary."""
    sess = await _get_owned_session_orm(db, session_id, principal)

    payer = await db.get(PayerORM, sess.payer_id) if sess.payer_id else None
    payer_name = payer.name if payer is not None else "Standard Insurance"

    segs = (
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
    redacted_turns = [
        {"role": s.role.value, "text": s.text_redacted, "start_ms": str(s.start_ms)} for s in segs
    ]

    denied_rows = (
        (
            await db.execute(
                select(EntityORM.span_text).where(
                    EntityORM.session_id == session_id,
                    EntityORM.eligible.is_(False),
                )
            )
        )
        .scalars()
        .all()
    )
    denied_findings = list(denied_rows)

    sug_rows = (
        await db.execute(
            select(SuggestionORM, CodeORM.label)
            .outerjoin(
                CodeORM,
                (CodeORM.code_system == SuggestionORM.code_system)
                & (CodeORM.code == SuggestionORM.code),
            )
            .where(SuggestionORM.session_id == session_id)
            .order_by(SuggestionORM.is_primary.desc(), SuggestionORM.confidence.desc())
        )
    ).all()

    diagnoses: list[dict[str, Any]] = []
    for sug, code_label in sug_rows:
        diagnoses.append(
            {
                "id": str(sug.id),
                "code": sug.code,
                "label": code_label or sug.code,
                "status": sug.status.value,
                "is_primary": bool(sug.is_primary),
                "confidence": round(float(sug.confidence), 3),
                "evidence_quote": sug.evidence_quote,
            }
        )

    active_diagnoses = [d for d in diagnoses if d["status"] != CardStatus.DECLINED.value]

    ledger = ServiceLedgerRepository(db)
    preview = await ledger.compute_preview(
        session_id=session_id,
        as_of_ms=payload.as_of_ms if payload.as_of_ms is not None else int(sess.audio_ms),
    )
    raw_lines = [
        {
            "cpt_code": ln.cpt_code,
            "is_timed": ln.is_timed,
            "minutes": ln.minutes,
            "units": ln.units,
            "modifiers": list(ln.modifiers),
            "diagnosis_pointers": [
                {"pointer": ptr, "icd_code": icd} for ptr, icd in ln.diagnosis_pointers
            ],
        }
        for ln in preview.lines
    ]
    enriched_lines, estimated_total_usd = estimate_billing_line_dollars(raw_lines)

    soap = await generate_clinical_soap_note(
        groq_settings=request.app.state.settings.groq,
        discipline=sess.discipline.value,
        payer_name=payer_name,
        timed_rule=preview.timed_rule.value,
        redacted_turns=redacted_turns,
        diagnoses=active_diagnoses,
        denied_findings=denied_findings,
        billing_lines=enriched_lines,
        total_minutes=preview.total_timed_minutes,
    )

    return {
        "session_id": str(session_id),
        "visit_summary": {
            "discipline": sess.discipline.value,
            "status": sess.status.value,
            "duration_ms": max(int(sess.audio_ms), payload.as_of_ms or 0),
            "turns_count": len(segs),
            "payer_name": payer_name,
        },
        "soap": {
            "chief_complaint": soap.chief_complaint,
            "subjective": soap.subjective,
            "objective": soap.objective,
            "assessment": soap.assessment,
            "plan": soap.plan,
            "generated_by_ai": soap.generated_by_ai,
        },
        "diagnoses": diagnoses,
        "denied_findings": sorted(set(denied_findings)),
        "billing": {
            "payer_name": payer_name,
            "timed_rule": preview.timed_rule.value,
            "total_timed_minutes": preview.total_timed_minutes,
            "total_timed_units": preview.total_timed_units,
            "estimated_total_usd": estimated_total_usd,
            "lines": enriched_lines,
            "tie_broken_codes": list(preview.tie_broken_codes),
            "active_services": [
                {
                    "id": str(s.id),
                    "cpt_code": s.cpt_code,
                    "status": s.status.value,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms,
                }
                for s in preview.active_services
            ],
        },
    }

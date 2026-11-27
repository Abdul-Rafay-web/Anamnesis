"""REST router for therapy service timers, live billing preview, and claim finalize."""

from __future__ import annotations

from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.api.deps import (
    get_audit_repo,
    get_current_user,
    get_oltp_session,
    get_session_repo,
    require_roles,
)
from anamnesis.billing.ledger import ServiceLedgerRepository, ServiceSegmentRecord
from anamnesis.db.repositories import AuditRepositoryProtocol, SessionRepositoryProtocol
from anamnesis.domain.enums import (
    Discipline,
    MinutePolicy,
    ServiceStatus,
    TimedRule,
    UserRole,
)
from anamnesis.domain.errors import ForbiddenError, NotFoundError
from anamnesis.domain.models import AuditEvent, AuthenticatedPrincipal, Session
from anamnesis.observability.context import get_request_id

router = APIRouter(prefix="/v1/sessions/{session_id}", tags=["billing"])


class StartServiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cpt_code: str = Field(min_length=4, max_length=16)
    start_ms: int = Field(ge=0)
    source: Literal["detected", "manual"] = "manual"
    evidence_segment_id: UUID | None = None


class StopServiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    end_ms: int = Field(gt=0)


class EditServiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start_ms: int = Field(ge=0)
    end_ms: int | None = None
    reason: str = Field(min_length=3, max_length=256)


class VoidServiceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=3, max_length=256)


class FinalizeClaimRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    clinician_attestation: bool
    as_of_ms: int | None = Field(default=None, ge=0)


class ServiceSegmentResponse(BaseModel):
    id: UUID
    session_id: UUID
    cpt_code: str
    is_timed: bool
    source: str
    status: ServiceStatus
    start_ms: int
    end_ms: int | None
    original: dict[str, Any] | None
    edited_reason: str | None


class BillingPreviewResponse(BaseModel):
    session_id: UUID
    discipline: Discipline
    timed_rule: TimedRule
    minute_policy: MinutePolicy
    engine_version: str
    total_timed_minutes: int
    total_timed_units: int
    lines: list[dict[str, Any]]
    ncci_warnings: list[dict[str, Any]]
    tie_broken_codes: list[str]
    active_services: list[ServiceSegmentResponse]


def _serialize_svc(rec: ServiceSegmentRecord) -> ServiceSegmentResponse:
    return ServiceSegmentResponse(
        id=rec.id,
        session_id=rec.session_id,
        cpt_code=rec.cpt_code,
        is_timed=rec.is_timed,
        source=rec.source,
        status=rec.status,
        start_ms=rec.start_ms,
        end_ms=rec.end_ms,
        original=rec.original,
        edited_reason=rec.edited_reason,
    )


async def _load_authorized_session(
    session_id: UUID,
    principal: AuthenticatedPrincipal,
    session_repo: SessionRepositoryProtocol,
) -> Session:
    sess = await session_repo.get_by_id(session_id)
    if sess is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    if principal.role != UserRole.ADMIN and sess.clinician_id != principal.user_id:
        msg = "You do not have access to this clinical session"
        raise ForbiddenError(msg)
    return sess


def get_service_ledger(
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> ServiceLedgerRepository:
    return ServiceLedgerRepository(db)


@router.post(
    "/services/start",
    response_model=ServiceSegmentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def start_service_timer(
    session_id: UUID,
    payload: StartServiceRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    ledger: Annotated[ServiceLedgerRepository, Depends(get_service_ledger)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> ServiceSegmentResponse:
    await _load_authorized_session(session_id, principal, session_repo)
    rec = await ledger.start_service(
        session_id=session_id,
        cpt_code=payload.cpt_code,
        start_ms=payload.start_ms,
        source=payload.source,
        evidence_segment_id=payload.evidence_segment_id,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="service.started",
            entity_type="service_segment",
            entity_id=rec.id,
            payload={
                "cpt_code": rec.cpt_code,
                "start_ms": rec.start_ms,
                "source": rec.source,
            },
            request_id=get_request_id(),
        )
    )
    return _serialize_svc(rec)


@router.post("/services/{service_id}/stop", response_model=ServiceSegmentResponse)
async def stop_service_timer(
    session_id: UUID,
    service_id: UUID,
    payload: StopServiceRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    ledger: Annotated[ServiceLedgerRepository, Depends(get_service_ledger)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> ServiceSegmentResponse:
    await _load_authorized_session(session_id, principal, session_repo)
    rec = await ledger.stop_service(
        session_id=session_id,
        service_id=service_id,
        end_ms=payload.end_ms,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="service.stopped",
            entity_type="service_segment",
            entity_id=rec.id,
            payload={"cpt_code": rec.cpt_code, "end_ms": rec.end_ms},
            request_id=get_request_id(),
        )
    )
    return _serialize_svc(rec)


@router.patch("/services/{service_id}", response_model=ServiceSegmentResponse)
async def edit_service_timer(
    session_id: UUID,
    service_id: UUID,
    payload: EditServiceRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    ledger: Annotated[ServiceLedgerRepository, Depends(get_service_ledger)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> ServiceSegmentResponse:
    await _load_authorized_session(session_id, principal, session_repo)
    rec = await ledger.edit_service(
        session_id=session_id,
        service_id=service_id,
        start_ms=payload.start_ms,
        end_ms=payload.end_ms,
        reason=payload.reason,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="service.edited",
            entity_type="service_segment",
            entity_id=rec.id,
            payload={
                "start_ms": rec.start_ms,
                "end_ms": rec.end_ms,
                "reason": payload.reason,
                "original": rec.original,
            },
            request_id=get_request_id(),
        )
    )
    return _serialize_svc(rec)


@router.post("/services/{service_id}/void", response_model=ServiceSegmentResponse)
async def void_service_timer(
    session_id: UUID,
    service_id: UUID,
    payload: VoidServiceRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    ledger: Annotated[ServiceLedgerRepository, Depends(get_service_ledger)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> ServiceSegmentResponse:
    await _load_authorized_session(session_id, principal, session_repo)
    rec = await ledger.void_service(
        session_id=session_id,
        service_id=service_id,
        reason=payload.reason,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="service.voided",
            entity_type="service_segment",
            entity_id=rec.id,
            payload={"reason": payload.reason},
            request_id=get_request_id(),
        )
    )
    return _serialize_svc(rec)


@router.get("/billing/preview", response_model=BillingPreviewResponse)
async def get_billing_preview(
    session_id: UUID,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    ledger: Annotated[ServiceLedgerRepository, Depends(get_service_ledger)],
    as_of_ms: Annotated[int | None, Query(ge=0)] = None,
) -> BillingPreviewResponse:
    await _load_authorized_session(session_id, principal, session_repo)
    prev = await ledger.compute_preview(session_id, as_of_ms=as_of_ms)
    return BillingPreviewResponse(
        session_id=prev.session_id,
        discipline=prev.discipline,
        timed_rule=prev.timed_rule,
        minute_policy=prev.minute_policy,
        engine_version=prev.engine_version,
        total_timed_minutes=prev.total_timed_minutes,
        total_timed_units=prev.total_timed_units,
        lines=[
            {
                "cpt_code": ln.cpt_code,
                "is_timed": ln.is_timed,
                "minutes": ln.minutes,
                "units": ln.units,
                "modifiers": list(ln.modifiers),
                "diagnosis_pointers": [
                    {"pointer": p, "icd_code": icd} for p, icd in ln.diagnosis_pointers
                ],
            }
            for ln in prev.lines
        ],
        ncci_warnings=[
            {
                "column1_code": w.column1_code,
                "column2_code": w.column2_code,
                "modifier_indicator": w.modifier_indicator,
                "severity": w.severity,
                "explanation": w.explanation,
            }
            for w in prev.ncci_warnings
        ],
        tie_broken_codes=list(prev.tie_broken_codes),
        active_services=[_serialize_svc(s) for s in prev.active_services],
    )


@router.post("/billing/finalize")
async def finalize_billing_claim(
    session_id: UUID,
    payload: FinalizeClaimRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    ledger: Annotated[ServiceLedgerRepository, Depends(get_service_ledger)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> dict[str, Any]:
    await _load_authorized_session(session_id, principal, session_repo)
    capsule = await ledger.finalize_claim(
        session_id,
        clinician_attestation=payload.clinician_attestation,
        as_of_ms=payload.as_of_ms,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="claim.finalized",
            entity_type="session",
            entity_id=session_id,
            payload={
                "claim_version": capsule["claim_version"],
                "claim_hash": capsule["claim_hash"],
                "total_timed_units": capsule["total_timed_units"],
            },
            request_id=get_request_id(),
        )
    )
    return capsule

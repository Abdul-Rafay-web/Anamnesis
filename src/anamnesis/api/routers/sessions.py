"""Clinical encounter session lifecycle router with Idempotency-Key and abandon escape hatch."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Response, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from anamnesis.api.deps import (
    get_audit_repo,
    get_current_user,
    get_envelope_cipher,
    get_idempotency_guard,
    get_session_repo,
    require_roles,
)
from anamnesis.api.idempotency import IdempotencyGuard
from anamnesis.db.repositories import AuditRepositoryProtocol, SessionRepositoryProtocol
from anamnesis.domain.enums import Discipline, SessionStatus, UserRole
from anamnesis.domain.errors import ForbiddenError, NotFoundError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import AuditEvent, AuthenticatedPrincipal, Session
from anamnesis.observability.context import get_request_id
from anamnesis.security.crypto import EnvelopeCipher, generate_dek

router = APIRouter(prefix="/v1/sessions", tags=["sessions"])


class CreateSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patient_id: UUID
    code_set_id: UUID
    discipline: Discipline
    payer_id: UUID | None = None


class RecordConsentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payer_id: UUID | None = None
    consent_method: str = Field(default="verbal_recorded", min_length=1, max_length=64)


class AbandonSessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=3, max_length=256)


class SessionResponse(BaseModel):
    id: UUID
    patient_id: UUID
    clinician_id: UUID
    payer_id: UUID | None
    code_set_id: UUID
    discipline: Discipline
    status: SessionStatus
    audio_ms: int
    consent_at: datetime | None
    started_at: datetime | None
    ended_at: datetime | None
    finalized_at: datetime | None


def _serialize_session(session: Session) -> dict[str, Any]:
    return SessionResponse(
        id=session.id,
        patient_id=session.patient_id,
        clinician_id=session.clinician_id,
        payer_id=session.payer_id,
        code_set_id=session.code_set_id,
        discipline=session.discipline,
        status=session.status,
        audio_ms=session.audio_ms,
        consent_at=session.consent_at,
        started_at=session.started_at,
        ended_at=session.ended_at,
        finalized_at=session.finalized_at,
    ).model_dump(mode="json")


def _assert_session_access(session: Session, principal: AuthenticatedPrincipal) -> None:
    if principal.role == UserRole.ADMIN:
        return
    if session.clinician_id != principal.user_id:
        msg = "You do not have access to this clinical session"
        raise ForbiddenError(msg)


@router.post("", response_model=SessionResponse, status_code=status.HTTP_201_CREATED)
async def create_session(
    payload: CreateSessionRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
    cipher: Annotated[EnvelopeCipher, Depends(get_envelope_cipher)],
    idempotency_guard: Annotated[IdempotencyGuard, Depends(get_idempotency_guard)],
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
) -> Response:
    """Create a scheduled visit session with a fresh AES-256-GCM per-session DEK."""

    async def _create() -> tuple[int, dict[str, Any]]:
        session_id = new_id()
        dek_wrapped = cipher.wrap_dek(generate_dek(), session_id=session_id)
        created = await session_repo.create_scheduled(
            session_id=session_id,
            patient_id=payload.patient_id,
            clinician_id=principal.user_id,
            payer_id=payload.payer_id,
            code_set_id=payload.code_set_id,
            discipline=payload.discipline,
            dek_wrapped=dek_wrapped,
        )
        await audit_repo.append(
            AuditEvent(
                actor_id=principal.user_id,
                action="session.created",
                entity_type="session",
                entity_id=created.id,
                payload={"discipline": created.discipline.value},
                request_id=get_request_id(),
            )
        )
        return status.HTTP_201_CREATED, _serialize_session(created)

    result = await idempotency_guard.execute(
        scope=f"POST:/v1/sessions:{principal.user_id}",
        idempotency_key=idempotency_key,
        payload=payload.model_dump(mode="json"),
        operation=_create,
    )
    headers = {"X-Idempotency-Replayed": "true"} if result.replayed else {}
    return JSONResponse(status_code=result.status_code, content=result.body, headers=headers)


@router.get("/{session_id}", response_model=SessionResponse)
async def get_session(
    session_id: UUID,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
) -> SessionResponse:
    """Fetch a single session by UUIDv7."""
    session = await session_repo.get_by_id(session_id)
    if session is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    _assert_session_access(session, principal)
    return SessionResponse.model_validate(_serialize_session(session))


@router.post("/{session_id}/consent", response_model=SessionResponse)
async def record_consent(
    session_id: UUID,
    payload: RecordConsentRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ASSISTANT, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> SessionResponse:
    """Record explicit patient auscultation consent and optionally bind payer_id."""
    existing = await session_repo.get_by_id(session_id)
    if existing is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    _assert_session_access(existing, principal)

    updated = await session_repo.record_consent(
        session_id,
        consent_at=datetime.now(UTC),
        payer_id=payload.payer_id,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="session.consent_recorded",
            entity_type="session",
            entity_id=updated.id,
            payload={"consent_method": payload.consent_method},
            request_id=get_request_id(),
        )
    )
    return SessionResponse.model_validate(_serialize_session(updated))


@router.post("/{session_id}/abandon", response_model=SessionResponse)
async def abandon_session(
    session_id: UUID,
    payload: AbandonSessionRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> SessionResponse:
    """Escape hatch to abandon a scheduled, live, or paused session cleanly."""
    existing = await session_repo.get_by_id(session_id)
    if existing is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    _assert_session_access(existing, principal)

    abandoned = await session_repo.abandon(session_id, ended_at=datetime.now(UTC))
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action="session.abandoned",
            entity_type="session",
            entity_id=abandoned.id,
            payload={"reason": payload.reason},
            request_id=get_request_id(),
        )
    )
    return SessionResponse.model_validate(_serialize_session(abandoned))

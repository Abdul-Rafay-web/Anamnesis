"""Clinician suggestion card listing and tap-to-accept/decline REST router."""

from __future__ import annotations

from typing import Annotated, Literal, Protocol
from uuid import UUID

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.api.deps import (
    get_audit_repo,
    get_current_user,
    get_oltp_session,
    get_session_repo,
    require_roles,
)
from anamnesis.db.models import SuggestionEventORM, SuggestionORM
from anamnesis.db.repositories import AuditRepositoryProtocol, SessionRepositoryProtocol
from anamnesis.domain.enums import CardStatus, CodeSystem, UserRole
from anamnesis.domain.errors import ForbiddenError, NotFoundError
from anamnesis.domain.models import AuditEvent, AuthenticatedPrincipal
from anamnesis.observability.context import get_request_id
from anamnesis.observability.metrics import CARDS_TOTAL

router = APIRouter(prefix="/v1/sessions/{session_id}/suggestions", tags=["suggestions"])


class SuggestionItemResponse(BaseModel):
    id: UUID
    session_id: UUID
    code_system: CodeSystem
    code: str
    confidence: float
    status: CardStatus
    is_primary: bool
    evidence_segment_id: UUID
    evidence_start: int
    evidence_end: int
    evidence_quote: str


class SuggestionListResponse(BaseModel):
    session_id: UUID
    count: int
    suggestions: list[SuggestionItemResponse]


class DecideSuggestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: Literal["accept", "decline"]
    is_primary: bool = False
    at_ms: int = Field(default=0, ge=0)


class SuggestionStoreProtocol(Protocol):
    async def list_for_session(self, session_id: UUID) -> list[SuggestionItemResponse]: ...
    async def apply_decision(
        self,
        *,
        session_id: UUID,
        suggestion_id: UUID,
        actor_id: UUID,
        decision: Literal["accept", "decline"],
        is_primary: bool,
        at_ms: int,
    ) -> SuggestionItemResponse: ...


class SqlSuggestionStore:
    """PostgreSQL store for clinician card decisions + append-only `suggestion_events`."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def list_for_session(self, session_id: UUID) -> list[SuggestionItemResponse]:
        rows = (
            (
                await self._db.execute(
                    select(SuggestionORM)
                    .where(SuggestionORM.session_id == session_id)
                    .order_by(SuggestionORM.is_primary.desc(), SuggestionORM.confidence.desc())
                )
            )
            .scalars()
            .all()
        )
        return [
            SuggestionItemResponse(
                id=r.id,
                session_id=r.session_id,
                code_system=r.code_system,
                code=r.code,
                confidence=float(r.confidence),
                status=r.status,
                is_primary=r.is_primary,
                evidence_segment_id=r.evidence_segment_id,
                evidence_start=r.evidence_start,
                evidence_end=r.evidence_end,
                evidence_quote=r.evidence_quote,
            )
            for r in rows
        ]

    async def apply_decision(
        self,
        *,
        session_id: UUID,
        suggestion_id: UUID,
        actor_id: UUID,
        decision: Literal["accept", "decline"],
        is_primary: bool,
        at_ms: int,
    ) -> SuggestionItemResponse:
        row = await self._db.get(SuggestionORM, suggestion_id)
        if row is None or row.session_id != session_id:
            msg = f"Suggestion {suggestion_id} not found in session {session_id}"
            raise NotFoundError(msg)

        if decision == "accept":
            if is_primary:
                await self._db.execute(
                    update(SuggestionORM)
                    .where(
                        SuggestionORM.session_id == session_id,
                        SuggestionORM.is_primary.is_(True),
                    )
                    .values(is_primary=False)
                )
            row.status = CardStatus.ACCEPTED
            row.is_primary = is_primary
        else:
            row.status = CardStatus.DECLINED
            row.is_primary = False

        await self._db.execute(
            insert(SuggestionEventORM).values(
                suggestion_id=suggestion_id,
                kind=decision,
                payload={"is_primary": row.is_primary},
                actor_id=actor_id,
                at_ms=at_ms,
            )
        )
        await self._db.flush()
        CARDS_TOTAL.labels(action=decision).inc()
        return SuggestionItemResponse(
            id=row.id,
            session_id=row.session_id,
            code_system=row.code_system,
            code=row.code,
            confidence=float(row.confidence),
            status=row.status,
            is_primary=row.is_primary,
            evidence_segment_id=row.evidence_segment_id,
            evidence_start=row.evidence_start,
            evidence_end=row.evidence_end,
            evidence_quote=row.evidence_quote,
        )


def get_suggestion_store(
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> SuggestionStoreProtocol:
    return SqlSuggestionStore(db)


@router.get("", response_model=SuggestionListResponse)
async def list_suggestions(
    session_id: UUID,
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    suggestion_store: Annotated[SuggestionStoreProtocol, Depends(get_suggestion_store)],
) -> SuggestionListResponse:
    sess = await session_repo.get_by_id(session_id)
    if sess is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    if principal.role != UserRole.ADMIN and sess.clinician_id != principal.user_id:
        msg = "You do not have access to this clinical session"
        raise ForbiddenError(msg)

    items = await suggestion_store.list_for_session(session_id)
    return SuggestionListResponse(session_id=session_id, count=len(items), suggestions=items)


@router.post("/{suggestion_id}/decide", response_model=SuggestionItemResponse)
async def decide_suggestion(
    session_id: UUID,
    suggestion_id: UUID,
    payload: DecideSuggestionRequest,
    principal: Annotated[
        AuthenticatedPrincipal,
        Depends(require_roles(UserRole.CLINICIAN, UserRole.ADMIN)),
    ],
    session_repo: Annotated[SessionRepositoryProtocol, Depends(get_session_repo)],
    suggestion_store: Annotated[SuggestionStoreProtocol, Depends(get_suggestion_store)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
) -> SuggestionItemResponse:
    sess = await session_repo.get_by_id(session_id)
    if sess is None:
        msg = f"Session {session_id} not found"
        raise NotFoundError(msg)
    if principal.role != UserRole.ADMIN and sess.clinician_id != principal.user_id:
        msg = "You do not have access to this clinical session"
        raise ForbiddenError(msg)

    updated = await suggestion_store.apply_decision(
        session_id=session_id,
        suggestion_id=suggestion_id,
        actor_id=principal.user_id,
        decision=payload.decision,
        is_primary=payload.is_primary,
        at_ms=payload.at_ms,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=principal.user_id,
            action=f"suggestion.{payload.decision}",
            entity_type="suggestion",
            entity_id=suggestion_id,
            payload={"code": updated.code, "is_primary": updated.is_primary},
            request_id=get_request_id(),
        )
    )
    return updated

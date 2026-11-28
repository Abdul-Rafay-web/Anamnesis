"""Authentication router: Argon2id login, rotating refresh tokens, logout, and /me."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.api.deps import (
    get_audit_repo,
    get_current_user,
    get_oltp_session,
    get_password_service,
    get_redis_client,
    get_refresh_repo,
    get_token_service,
    get_user_repo,
)
from anamnesis.db.models import UserORM
from anamnesis.db.repositories import AuditRepositoryProtocol, UserRepositoryProtocol
from anamnesis.domain.enums import Discipline, UserRole
from anamnesis.domain.errors import ConflictError, UnauthorizedError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import AuditEvent, AuthenticatedPrincipal
from anamnesis.observability.context import get_request_id
from anamnesis.security.auth import PasswordService, RefreshTokenStore, TokenService
from anamnesis.security.rate_limit import AUTH_LOGIN_LIMIT_PER_MIN, SlidingWindowRateLimiter

router = APIRouter(prefix="/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=1, max_length=256)


class RegisterClinicianRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=256)
    discipline: Discipline = Discipline.PT


class RefreshRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str = Field(min_length=16, max_length=256)


class LogoutRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    refresh_token: str = Field(min_length=16, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "Bearer"  # noqa: S105
    expires_in: int


class MeResponse(BaseModel):
    user_id: UUID
    role: UserRole
    discipline: Discipline | None


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register_clinician(
    payload: RegisterClinicianRequest,
    user_repo: Annotated[UserRepositoryProtocol, Depends(get_user_repo)],
    refresh_repo: Annotated[RefreshTokenStore, Depends(get_refresh_repo)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
    password_service: Annotated[PasswordService, Depends(get_password_service)],
    token_service: Annotated[TokenService, Depends(get_token_service)],
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
    redis: Annotated[object, Depends(get_redis_client)],
) -> TokenResponse:
    """Provision a new clinician account with Argon2id hashing and immediate token issuance."""
    limiter = SlidingWindowRateLimiter(redis=redis)
    await limiter.enforce(
        "auth.register",
        payload.email.strip().lower(),
        limit=AUTH_LOGIN_LIMIT_PER_MIN,
    )
    existing = await user_repo.get_by_email(payload.email.strip().lower())
    if existing is not None:
        msg = "An account with this clinical email already exists"
        raise ConflictError(msg)

    user_id = new_id()
    pw_hash = password_service.hash_password(payload.password)
    await db.execute(
        insert(UserORM).values(
            id=user_id,
            email=payload.email.strip().lower(),
            password_hash=pw_hash,
            role=UserRole.CLINICIAN,
            discipline=payload.discipline,
            is_active=True,
        )
    )
    await db.flush()
    created = await user_repo.get_by_id(user_id)
    if created is None:
        msg = "Unable to create clinician account"
        raise UnauthorizedError(msg)

    pair = await token_service.issue_token_pair(created, refresh_repo)
    await audit_repo.append(
        AuditEvent(
            actor_id=created.id,
            action="auth.register",
            entity_type="user",
            entity_id=created.id,
            payload={"discipline": payload.discipline.value},
            request_id=get_request_id(),
        )
    )
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        token_type=pair.token_type,
        expires_in=pair.expires_in_seconds,
    )


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest,
    user_repo: Annotated[UserRepositoryProtocol, Depends(get_user_repo)],
    refresh_repo: Annotated[RefreshTokenStore, Depends(get_refresh_repo)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
    password_service: Annotated[PasswordService, Depends(get_password_service)],
    token_service: Annotated[TokenService, Depends(get_token_service)],
) -> TokenResponse:
    """Authenticate with email + password and issue an access/refresh token pair."""
    user = await user_repo.get_by_email(payload.email)
    if (
        user is None
        or not user.is_active
        or not password_service.verify_password(user.password_hash, payload.password)
    ):
        msg = "Invalid email or password"
        raise UnauthorizedError(msg)

    if password_service.needs_rehash(user.password_hash):
        new_hash = password_service.hash_password(payload.password)
        await user_repo.update_password_hash(user.id, new_hash)

    pair = await token_service.issue_token_pair(user, refresh_repo)
    await audit_repo.append(
        AuditEvent(
            actor_id=user.id,
            action="auth.login",
            entity_type="user",
            entity_id=user.id,
            request_id=get_request_id(),
        )
    )
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        token_type=pair.token_type,
        expires_in=pair.expires_in_seconds,
    )


@router.post("/refresh", response_model=TokenResponse)
async def refresh(
    payload: RefreshRequest,
    user_repo: Annotated[UserRepositoryProtocol, Depends(get_user_repo)],
    refresh_repo: Annotated[RefreshTokenStore, Depends(get_refresh_repo)],
    audit_repo: Annotated[AuditRepositoryProtocol, Depends(get_audit_repo)],
    token_service: Annotated[TokenService, Depends(get_token_service)],
) -> TokenResponse:
    """Rotate a single-use refresh token (replaying an old token revokes the entire family)."""
    user, pair = await token_service.rotate_refresh_token(
        payload.refresh_token,
        token_store=refresh_repo,
        user_store=user_repo,
    )
    await audit_repo.append(
        AuditEvent(
            actor_id=user.id,
            action="auth.refresh",
            entity_type="user",
            entity_id=user.id,
            request_id=get_request_id(),
        )
    )
    return TokenResponse(
        access_token=pair.access_token,
        refresh_token=pair.refresh_token,
        token_type=pair.token_type,
        expires_in=pair.expires_in_seconds,
    )


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    payload: LogoutRequest,
    refresh_repo: Annotated[RefreshTokenStore, Depends(get_refresh_repo)],
    token_service: Annotated[TokenService, Depends(get_token_service)],
) -> Response:
    """Revoke the refresh token family so no further refresh tokens can be minted."""
    await token_service.revoke_refresh_token(payload.refresh_token, token_store=refresh_repo)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me", response_model=MeResponse)
async def me(
    principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
) -> MeResponse:
    """Return the authenticated principal's opaque identity and role."""
    return MeResponse(
        user_id=principal.user_id,
        role=principal.role,
        discipline=principal.discipline,
    )

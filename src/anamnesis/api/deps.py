"""FastAPI dependency providers for OLTP sessions, auth, crypto, and repositories."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable
from typing import Annotated, Any

from fastapi import Depends, Header, Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.api.idempotency import IdempotencyGuard
from anamnesis.config import Settings
from anamnesis.db.redis import create_redis_client
from anamnesis.db.repositories import (
    AuditRepository,
    AuditRepositoryProtocol,
    CodeRepository,
    CodeRepositoryProtocol,
    RefreshTokenRepository,
    SessionRepository,
    SessionRepositoryProtocol,
    UserRepository,
    UserRepositoryProtocol,
)
from anamnesis.domain.enums import UserRole
from anamnesis.domain.errors import ForbiddenError, UnauthorizedError
from anamnesis.domain.models import AuthenticatedPrincipal
from anamnesis.security.auth import PasswordService, RefreshTokenStore, TokenService
from anamnesis.security.crypto import EnvelopeCipher


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


async def get_redis_client(request: Request) -> AsyncIterator[Any]:
    if os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"):
        client = create_redis_client(request.app.state.settings)
        try:
            yield client
        finally:
            await client.aclose()
    else:
        yield request.app.state.redis


async def get_oltp_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield a transactional OLTP AsyncSession bound to the 2s statement_timeout pool."""
    factory: async_sessionmaker[AsyncSession] = request.app.state.oltp_session_factory
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def get_job_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Yield a transactional Job AsyncSession bound to the isolated 60s batch/review pool."""
    factory: async_sessionmaker[AsyncSession] = getattr(
        request.app.state,
        "job_session_factory",
        request.app.state.oltp_session_factory,
    )
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


def get_password_service(request: Request) -> PasswordService:
    svc: PasswordService = request.app.state.password_service
    return svc


def get_token_service(request: Request) -> TokenService:
    svc: TokenService = request.app.state.token_service
    return svc


def get_envelope_cipher(request: Request) -> EnvelopeCipher:
    cipher: EnvelopeCipher = request.app.state.envelope_cipher
    return cipher


def get_idempotency_guard(
    redis: Annotated[Any, Depends(get_redis_client)],
) -> IdempotencyGuard:
    return IdempotencyGuard(redis)


def get_user_repo(
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> UserRepositoryProtocol:
    return UserRepository(db)


def get_refresh_repo(
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> RefreshTokenStore:
    return RefreshTokenRepository(db)


def get_session_repo(
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> SessionRepositoryProtocol:
    return SessionRepository(db)


def get_code_repo(
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> CodeRepositoryProtocol:
    return CodeRepository(db)


def get_audit_repo(
    db: Annotated[AsyncSession, Depends(get_oltp_session)],
) -> AuditRepositoryProtocol:
    return AuditRepository(db)


def get_current_user(
    authorization: Annotated[str | None, Header()] = None,
    token_service: Annotated[TokenService, Depends(get_token_service)] = ...,  # type: ignore[assignment]
) -> AuthenticatedPrincipal:
    """Validate Bearer JWT from the Authorization header."""
    if not authorization:
        msg = "Missing Authorization header"
        raise UnauthorizedError(msg)
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        msg = "Authorization header must use Bearer scheme"
        raise UnauthorizedError(msg)
    return token_service.decode_access_token(token.strip())


def require_roles(
    *allowed_roles: UserRole,
) -> Callable[[AuthenticatedPrincipal], AuthenticatedPrincipal]:
    """Dependency factory enforcing role-based access control."""
    allowed = frozenset(allowed_roles)

    def _checker(
        principal: Annotated[AuthenticatedPrincipal, Depends(get_current_user)],
    ) -> AuthenticatedPrincipal:
        if principal.role not in allowed:
            msg = f"Role '{principal.role.value}' is not permitted for this action"
            raise ForbiddenError(msg)
        return principal

    return _checker

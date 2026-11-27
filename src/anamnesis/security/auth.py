"""Argon2id password hashing, short-lived JWT access tokens, and rotating refresh tokens.

Security design:
  - Passwords: Argon2id (memory-hard, GPU/ASIC-resistant, OWASP-recommended parameters).
  - Access Tokens: 15-minute JWTs carrying only opaque UUIDs and role/discipline claims
    (zero PHI/emails inside JWT payloads).
  - Refresh Tokens: High-entropy opaque 32-byte tokens stored only as SHA-256 hashes
    with a `family_id`. Every refresh rotates the token and marks the previous token as
    used (`used_at`). If a previously used token is presented again, that indicates
    token theft / replay — the entire `family_id` is immediately revoked.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import UUID

import jwt
from argon2 import PasswordHasher as _Argon2Hasher
from argon2 import Type as Argon2Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from anamnesis.config import SecuritySettings
from anamnesis.domain.enums import Discipline, UserRole
from anamnesis.domain.errors import UnauthorizedError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import AuthenticatedPrincipal, RefreshTokenRecord, User


class PasswordService:
    """OWASP-aligned Argon2id password hasher and verifier."""

    def __init__(
        self,
        *,
        time_cost: int = 3,
        memory_cost: int = 65536,
        parallelism: int = 4,
    ) -> None:
        self._hasher = _Argon2Hasher(
            time_cost=time_cost,
            memory_cost=memory_cost,
            parallelism=parallelism,
            type=Argon2Type.ID,
        )

    def hash_password(self, plain_password: str) -> str:
        """Hash a plaintext password with Argon2id and a unique random salt."""
        return self._hasher.hash(plain_password)

    def verify_password(self, password_hash: str, plain_password: str) -> bool:
        """Constant-time verification returning False on mismatch or malformed hash."""
        try:
            return self._hasher.verify(password_hash, plain_password)
        except (VerifyMismatchError, VerificationError, InvalidHashError):
            return False

    def needs_rehash(self, password_hash: str) -> bool:
        """Return True if stored hash parameters are weaker than current settings."""
        return self._hasher.check_needs_rehash(password_hash)


def hash_refresh_token(raw_token: str) -> str:
    """Return hex SHA-256 digest of a high-entropy opaque refresh token."""
    return hashlib.sha256(raw_token.encode("ascii")).hexdigest()


def generate_refresh_token() -> tuple[str, str]:
    """Return (raw_opaque_token, sha256_hex_digest)."""
    raw = secrets.token_urlsafe(32)
    return raw, hash_refresh_token(raw)


@dataclass(frozen=True, slots=True)
class TokenPair:
    """Issued access JWT + opaque single-use refresh token."""

    access_token: str
    refresh_token: str
    expires_in_seconds: int
    token_type: str = "Bearer"  # noqa: S105


class RefreshTokenStore(Protocol):
    """Repository contract for rotating single-use refresh token families."""

    async def create_token(
        self,
        *,
        token_id: UUID,
        user_id: UUID,
        family_id: UUID,
        token_hash: str,
        expires_at: datetime,
    ) -> RefreshTokenRecord: ...

    async def get_by_hash(self, token_hash: str) -> RefreshTokenRecord | None: ...

    async def mark_used(self, token_id: UUID, *, used_at: datetime) -> None: ...

    async def revoke_family(self, family_id: UUID, *, revoked_at: datetime) -> int: ...


class UserLookupStore(Protocol):
    """Minimal user lookup contract for token issuance & refresh."""

    async def get_by_id(self, user_id: UUID) -> User | None: ...


class TokenService:
    """Issues and verifies JWT access tokens and manages refresh token rotation."""

    def __init__(self, settings: SecuritySettings) -> None:
        self._secret = settings.jwt_secret_key.get_secret_value()
        self._algorithm = settings.jwt_algorithm
        self._access_ttl = timedelta(minutes=settings.access_token_ttl_minutes)
        self._refresh_ttl = timedelta(days=settings.refresh_token_ttl_days)

    def create_access_token(self, user: User, *, now: datetime | None = None) -> tuple[str, int]:
        """Mint a short-lived JWT access token with zero PHI claims."""
        issued_at = now or datetime.now(UTC)
        expires_at = issued_at + self._access_ttl
        payload = {
            "sub": str(user.id),
            "role": user.role.value,
            "discipline": user.discipline.value if user.discipline is not None else None,
            "jti": str(new_id()),
            "typ": "access",
            "iat": int(issued_at.timestamp()),
            "exp": int(expires_at.timestamp()),
        }
        encoded = jwt.encode(payload, self._secret, algorithm=self._algorithm)
        return encoded, int(self._access_ttl.total_seconds())

    def decode_access_token(self, token: str) -> AuthenticatedPrincipal:
        """Verify JWT signature, expiry, and type claim, returning an AuthenticatedPrincipal."""
        try:
            claims = jwt.decode(
                token,
                self._secret,
                algorithms=[self._algorithm],
                options={"require": ["sub", "role", "jti", "typ", "exp", "iat"]},
            )
        except jwt.PyJWTError as exc:
            msg = "Invalid or expired access token"
            raise UnauthorizedError(msg) from exc

        if claims.get("typ") != "access":
            msg = "Token is not an access token"
            raise UnauthorizedError(msg)

        try:
            user_id = UUID(str(claims["sub"]))
            role = UserRole(str(claims["role"]))
            raw_disc = claims.get("discipline")
            discipline = Discipline(str(raw_disc)) if raw_disc is not None else None
            jti = str(claims["jti"])
        except (ValueError, KeyError) as exc:
            msg = "Malformed access token claims"
            raise UnauthorizedError(msg) from exc

        return AuthenticatedPrincipal(
            user_id=user_id,
            role=role,
            discipline=discipline,
            token_jti=jti,
        )

    async def issue_token_pair(
        self,
        user: User,
        store: RefreshTokenStore,
        *,
        family_id: UUID | None = None,
        now: datetime | None = None,
    ) -> TokenPair:
        """Issue a new access JWT and persist a fresh single-use refresh token."""
        current = now or datetime.now(UTC)
        access_token, expires_in = self.create_access_token(user, now=current)
        raw_refresh, token_hash = generate_refresh_token()
        await store.create_token(
            token_id=new_id(),
            user_id=user.id,
            family_id=family_id or new_id(),
            token_hash=token_hash,
            expires_at=current + self._refresh_ttl,
        )
        return TokenPair(
            access_token=access_token,
            refresh_token=raw_refresh,
            expires_in_seconds=expires_in,
        )

    async def rotate_refresh_token(
        self,
        raw_refresh_token: str,
        *,
        token_store: RefreshTokenStore,
        user_store: UserLookupStore,
        now: datetime | None = None,
    ) -> tuple[User, TokenPair]:
        """Rotate a single-use refresh token, revoking the entire family on reuse."""
        current = now or datetime.now(UTC)
        digest = hash_refresh_token(raw_refresh_token)
        record = await token_store.get_by_hash(digest)
        if record is None:
            msg = "Invalid refresh token"
            raise UnauthorizedError(msg)

        # Reuse detection: a previously consumed or revoked token was replayed!
        if record.used_at is not None or record.revoked_at is not None:
            await token_store.revoke_family(record.family_id, revoked_at=current)
            msg = "Refresh token reuse detected; session family revoked"
            raise UnauthorizedError(msg)

        if record.expires_at <= current:
            await token_store.revoke_family(record.family_id, revoked_at=current)
            msg = "Refresh token expired"
            raise UnauthorizedError(msg)

        user = await user_store.get_by_id(record.user_id)
        if user is None or not user.is_active:
            await token_store.revoke_family(record.family_id, revoked_at=current)
            msg = "Account is inactive or unavailable"
            raise UnauthorizedError(msg)

        await token_store.mark_used(record.id, used_at=current)
        pair = await self.issue_token_pair(
            user,
            token_store,
            family_id=record.family_id,
            now=current,
        )
        return user, pair

    async def revoke_refresh_token(
        self,
        raw_refresh_token: str,
        *,
        token_store: RefreshTokenStore,
        now: datetime | None = None,
    ) -> bool:
        """Revoke the token family associated with the supplied refresh token."""
        current = now or datetime.now(UTC)
        record = await token_store.get_by_hash(hash_refresh_token(raw_refresh_token))
        if record is None:
            return False
        await token_store.revoke_family(record.family_id, revoked_at=current)
        return True

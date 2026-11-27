"""Unit tests for Argon2id password hashing, JWT access tokens, and refresh rotation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import jwt
import pytest
from pydantic import SecretStr

from anamnesis.config import SecuritySettings
from anamnesis.domain.enums import Discipline, UserRole
from anamnesis.domain.errors import UnauthorizedError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import RefreshTokenRecord, User
from anamnesis.security.auth import PasswordService, TokenService


class _InMemoryRefreshStore:
    def __init__(self) -> None:
        self._by_id: dict[UUID, RefreshTokenRecord] = {}
        self._by_hash: dict[str, RefreshTokenRecord] = {}

    async def create_token(
        self,
        *,
        token_id: UUID,
        user_id: UUID,
        family_id: UUID,
        token_hash: str,
        expires_at: datetime,
    ) -> RefreshTokenRecord:
        rec = RefreshTokenRecord(
            id=token_id,
            user_id=user_id,
            family_id=family_id,
            token_hash=token_hash,
            expires_at=expires_at,
            used_at=None,
            revoked_at=None,
            created_at=datetime.now(UTC),
        )
        self._by_id[token_id] = rec
        self._by_hash[token_hash] = rec
        return rec

    async def get_by_hash(self, token_hash: str) -> RefreshTokenRecord | None:
        return self._by_hash.get(token_hash)

    async def mark_used(self, token_id: UUID, *, used_at: datetime) -> None:
        old = self._by_id[token_id]
        updated = RefreshTokenRecord(
            id=old.id,
            user_id=old.user_id,
            family_id=old.family_id,
            token_hash=old.token_hash,
            expires_at=old.expires_at,
            used_at=used_at,
            revoked_at=old.revoked_at,
            created_at=old.created_at,
        )
        self._by_id[token_id] = updated
        self._by_hash[old.token_hash] = updated

    async def revoke_family(self, family_id: UUID, *, revoked_at: datetime) -> int:
        count = 0
        for token_id, old in list(self._by_id.items()):
            if old.family_id == family_id and old.revoked_at is None:
                updated = RefreshTokenRecord(
                    id=old.id,
                    user_id=old.user_id,
                    family_id=old.family_id,
                    token_hash=old.token_hash,
                    expires_at=old.expires_at,
                    used_at=old.used_at,
                    revoked_at=revoked_at,
                    created_at=old.created_at,
                )
                self._by_id[token_id] = updated
                self._by_hash[old.token_hash] = updated
                count += 1
        return count


class _InMemoryUserStore:
    def __init__(self, user: User) -> None:
        self._users = {user.id: user}

    async def get_by_id(self, user_id: UUID) -> User | None:
        return self._users.get(user_id)


def _sample_user(pw_hash: str = "unused") -> User:
    return User(
        id=new_id(),
        email="dr.ayesha@clinic.example",
        password_hash=pw_hash,
        role=UserRole.CLINICIAN,
        discipline=Discipline.PT,
        is_active=True,
        created_at=datetime.now(UTC),
    )


def _token_service() -> TokenService:
    settings = SecuritySettings(
        jwt_secret_key=SecretStr("unit-test-secret-key-at-least-32-bytes-long"),
        access_token_ttl_minutes=15,
        refresh_token_ttl_days=14,
    )
    return TokenService(settings)


def test_argon2id_password_hashing_and_verification() -> None:
    # Lower memory/time cost only in unit test for millisecond speed
    svc = PasswordService(time_cost=1, memory_cost=8192, parallelism=1)
    hashed = svc.hash_password("S3cur3-Therapy-Pass!")
    assert hashed.startswith("$argon2id$")
    assert svc.verify_password(hashed, "S3cur3-Therapy-Pass!") is True
    assert svc.verify_password(hashed, "wrong-password") is False
    assert svc.verify_password("not-a-valid-hash", "anything") is False


def test_access_token_roundtrip_contains_zero_phi() -> None:
    svc = _token_service()
    user = _sample_user()
    token, ttl = svc.create_access_token(user)
    assert ttl == 900

    # Verify zero email/PHI in raw JWT claims
    raw_claims = jwt.decode(token, options={"verify_signature": False})
    assert "email" not in raw_claims
    assert user.email not in str(raw_claims)

    principal = svc.decode_access_token(token)
    assert principal.user_id == user.id
    assert principal.role == UserRole.CLINICIAN
    assert principal.discipline == Discipline.PT


def test_expired_access_token_rejected() -> None:
    svc = _token_service()
    user = _sample_user()
    past = datetime.now(UTC) - timedelta(minutes=20)
    token, _ = svc.create_access_token(user, now=past)
    with pytest.raises(UnauthorizedError):
        svc.decode_access_token(token)


async def test_refresh_rotation_and_reuse_detection_revokes_entire_family() -> None:
    svc = _token_service()
    user = _sample_user()
    refresh_store = _InMemoryRefreshStore()
    user_store = _InMemoryUserStore(user)

    pair1 = await svc.issue_token_pair(user, refresh_store)
    _, pair2 = await svc.rotate_refresh_token(
        pair1.refresh_token,
        token_store=refresh_store,
        user_store=user_store,
    )
    assert pair2.refresh_token != pair1.refresh_token

    # Replaying pair1 (stolen old refresh token) MUST fail AND revoke pair2's family!
    with pytest.raises(UnauthorizedError, match="reuse detected"):
        await svc.rotate_refresh_token(
            pair1.refresh_token,
            token_store=refresh_store,
            user_store=user_store,
        )

    # Now pair2 (the legitimate user's active token in the same family) must ALSO be revoked
    with pytest.raises(UnauthorizedError):
        await svc.rotate_refresh_token(
            pair2.refresh_token,
            token_store=refresh_store,
            user_store=user_store,
        )

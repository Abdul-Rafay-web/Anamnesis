"""End-to-end FastAPI unit tests for Phase 1 REST routers & RFC 9457 Problem Details."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

import httpx
import pytest

from anamnesis.api.deps import (
    get_audit_repo,
    get_code_repo,
    get_idempotency_guard,
    get_password_service,
    get_refresh_repo,
    get_session_repo,
    get_user_repo,
)
from anamnesis.api.idempotency import IdempotencyGuard
from anamnesis.api.problem import PROBLEM_MEDIA_TYPE
from anamnesis.domain.enums import CodeSystem, Discipline, SessionStatus, UserRole
from anamnesis.domain.errors import NotFoundError, StateTransitionError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import (
    AuditEvent,
    Code,
    CodeSearchHit,
    RefreshTokenRecord,
    Session,
    User,
)
from anamnesis.main import create_app
from anamnesis.security.auth import PasswordService


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None, nx: bool = False) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.kv:
                del self.kv[key]
                removed += 1
        return removed


class _FakeEngine:
    async def dispose(self) -> None:
        return None


class _FakeUserRepo:
    def __init__(self, users: list[User]) -> None:
        self._by_id = {u.id: u for u in users}
        self._by_email = {u.email.lower(): u for u in users}

    async def get_by_id(self, user_id: UUID) -> User | None:
        return self._by_id.get(user_id)

    async def get_by_email(self, email: str) -> User | None:
        return self._by_email.get(email.strip().lower())

    async def update_password_hash(self, user_id: UUID, password_hash: str) -> None:
        return None


class _FakeRefreshRepo:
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
        upd = RefreshTokenRecord(
            id=old.id,
            user_id=old.user_id,
            family_id=old.family_id,
            token_hash=old.token_hash,
            expires_at=old.expires_at,
            used_at=used_at,
            revoked_at=old.revoked_at,
            created_at=old.created_at,
        )
        self._by_id[token_id] = upd
        self._by_hash[old.token_hash] = upd

    async def revoke_family(self, family_id: UUID, *, revoked_at: datetime) -> int:
        cnt = 0
        for tid, old in list(self._by_id.items()):
            if old.family_id == family_id and old.revoked_at is None:
                upd = RefreshTokenRecord(
                    id=old.id,
                    user_id=old.user_id,
                    family_id=old.family_id,
                    token_hash=old.token_hash,
                    expires_at=old.expires_at,
                    used_at=old.used_at,
                    revoked_at=revoked_at,
                    created_at=old.created_at,
                )
                self._by_id[tid] = upd
                self._by_hash[old.token_hash] = upd
                cnt += 1
        return cnt


class _FakeSessionRepo:
    def __init__(self) -> None:
        self.sessions: dict[UUID, Session] = {}

    async def create_scheduled(
        self,
        *,
        session_id: UUID,
        patient_id: UUID,
        clinician_id: UUID,
        payer_id: UUID | None,
        code_set_id: UUID,
        discipline: Discipline,
        dek_wrapped: bytes,
    ) -> Session:
        sess = Session(
            id=session_id,
            patient_id=patient_id,
            clinician_id=clinician_id,
            payer_id=payer_id,
            code_set_id=code_set_id,
            discipline=discipline,
            status=SessionStatus.SCHEDULED,
            dek_wrapped=dek_wrapped,
        )
        self.sessions[session_id] = sess
        return sess

    async def get_by_id(self, session_id: UUID) -> Session | None:
        return self.sessions.get(session_id)

    async def record_consent(
        self,
        session_id: UUID,
        *,
        consent_at: datetime,
        payer_id: UUID | None = None,
    ) -> Session:
        existing = self.sessions.get(session_id)
        if existing is None:
            raise NotFoundError("not found")
        if existing.status not in {SessionStatus.SCHEDULED, SessionStatus.PAUSED}:
            raise StateTransitionError("invalid state")
        updated = Session(
            id=existing.id,
            patient_id=existing.patient_id,
            clinician_id=existing.clinician_id,
            payer_id=payer_id or existing.payer_id,
            code_set_id=existing.code_set_id,
            discipline=existing.discipline,
            status=existing.status,
            consent_at=consent_at,
            dek_wrapped=existing.dek_wrapped,
        )
        self.sessions[session_id] = updated
        return updated

    async def abandon(self, session_id: UUID, *, ended_at: datetime) -> Session:
        existing = self.sessions.get(session_id)
        if existing is None:
            raise NotFoundError("not found")
        if existing.status not in {
            SessionStatus.SCHEDULED,
            SessionStatus.LIVE,
            SessionStatus.PAUSED,
        }:
            raise StateTransitionError("cannot abandon")
        updated = Session(
            id=existing.id,
            patient_id=existing.patient_id,
            clinician_id=existing.clinician_id,
            payer_id=existing.payer_id,
            code_set_id=existing.code_set_id,
            discipline=existing.discipline,
            status=SessionStatus.ABANDONED,
            consent_at=existing.consent_at,
            ended_at=ended_at,
            dek_wrapped=existing.dek_wrapped,
        )
        self.sessions[session_id] = updated
        return updated


class _FakeCodeRepo:
    async def search_lexical(
        self,
        query: str,
        *,
        code_system: CodeSystem | None = None,
        code_set_id: UUID | None = None,
        limit: int = 20,
    ) -> list[CodeSearchHit]:
        sample = Code(
            code_system=CodeSystem.ICD10CM,
            code="M25.561",
            label="Pain in right knee",
            parent_code="M25",
        )
        if code_system is not None and code_system != sample.code_system:
            return []
        if "knee" in query.lower() or "m25" in query.lower():
            return [CodeSearchHit(code=sample, rank=1.5)]
        return []


class _FakeAuditRepo:
    def __init__(self) -> None:
        self.events: list[AuditEvent] = []

    async def append(self, event: AuditEvent) -> None:
        self.events.append(event)


@pytest.fixture
def p1_test_harness() -> tuple[Any, _FakeSessionRepo, _FakeAuditRepo]:
    pw_svc = PasswordService(time_cost=1, memory_cost=8192, parallelism=1)
    clinician = User(
        id=new_id(),
        email="pt@clinic.example",
        password_hash=pw_svc.hash_password("ClinicianPass123!"),
        role=UserRole.CLINICIAN,
        discipline=Discipline.PT,
        is_active=True,
        created_at=datetime.now(UTC),
    )
    coder = User(
        id=new_id(),
        email="coder@clinic.example",
        password_hash=pw_svc.hash_password("CoderPass123!"),
        role=UserRole.CODER,
        discipline=None,
        is_active=True,
        created_at=datetime.now(UTC),
    )
    fake_redis = _FakeRedis()
    fake_engine: Any = _FakeEngine()
    user_repo = _FakeUserRepo([clinician, coder])
    refresh_repo = _FakeRefreshRepo()
    session_repo = _FakeSessionRepo()
    code_repo = _FakeCodeRepo()
    audit_repo = _FakeAuditRepo()

    app = create_app(
        oltp_engine=fake_engine,
        job_engine=fake_engine,
        redis_client=fake_redis,
    )
    app.dependency_overrides[get_password_service] = lambda: pw_svc
    app.dependency_overrides[get_user_repo] = lambda: user_repo
    app.dependency_overrides[get_refresh_repo] = lambda: refresh_repo
    app.dependency_overrides[get_session_repo] = lambda: session_repo
    app.dependency_overrides[get_code_repo] = lambda: code_repo
    app.dependency_overrides[get_audit_repo] = lambda: audit_repo
    app.dependency_overrides[get_idempotency_guard] = lambda: IdempotencyGuard(fake_redis)
    return app, session_repo, audit_repo


async def test_p1_auth_session_idempotency_and_code_search_flow(
    p1_test_harness: tuple[Any, _FakeSessionRepo, _FakeAuditRepo],
) -> None:
    app, session_repo, audit_repo = p1_test_harness

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Login with bad password returns RFC 9457 application/problem+json
            bad = await client.post(
                "/v1/auth/login",
                json={"email": "pt@clinic.example", "password": "wrong"},
            )
            assert bad.status_code == 401
            assert PROBLEM_MEDIA_TYPE in bad.headers["content-type"]
            assert bad.json()["type"] == "https://anamnesis.dev/problems/unauthorized"

            # 2. Valid clinician login
            login = await client.post(
                "/v1/auth/login",
                json={"email": "pt@clinic.example", "password": "ClinicianPass123!"},
            )
            assert login.status_code == 200
            tokens = login.json()
            headers = {"Authorization": f"Bearer {tokens['access_token']}"}

            # 3. /v1/auth/me
            me = await client.get("/v1/auth/me", headers=headers)
            assert me.status_code == 200
            assert me.json()["role"] == "clinician"

            # 4. Create session with Idempotency-Key -> replay returns exact same session ID
            body = {
                "patient_id": str(new_id()),
                "code_set_id": str(new_id()),
                "discipline": "pt",
            }
            c1 = await client.post(
                "/v1/sessions",
                json=body,
                headers={**headers, "Idempotency-Key": "clinic-wifi-retry-1"},
            )
            assert c1.status_code == 201
            c2 = await client.post(
                "/v1/sessions",
                json=body,
                headers={**headers, "Idempotency-Key": "clinic-wifi-retry-1"},
            )
            assert c2.status_code == 201
            assert c2.headers.get("x-idempotency-replayed") == "true"
            assert c2.json()["id"] == c1.json()["id"]
            assert len(session_repo.sessions) == 1

            # 5. Reusing same Idempotency-Key with different payload -> 409 RFC 9457
            conflict = await client.post(
                "/v1/sessions",
                json={**body, "discipline": "ot"},
                headers={**headers, "Idempotency-Key": "clinic-wifi-retry-1"},
            )
            assert conflict.status_code == 409
            assert PROBLEM_MEDIA_TYPE in conflict.headers["content-type"]

            # 6. Record consent + bind payer
            session_id = c1.json()["id"]
            payer_id = str(new_id())
            consent = await client.post(
                f"/v1/sessions/{session_id}/consent",
                json={"payer_id": payer_id},
                headers=headers,
            )
            assert consent.status_code == 200
            assert consent.json()["consent_at"] is not None
            assert consent.json()["payer_id"] == payer_id

            # 7. Abandon escape hatch
            abandoned = await client.post(
                f"/v1/sessions/{session_id}/abandon",
                json={"reason": "Patient rescheduled before start"},
                headers=headers,
            )
            assert abandoned.status_code == 200
            assert abandoned.json()["status"] == "abandoned"

            # 8. Code search
            search = await client.get("/v1/codes/search?q=knee", headers=headers)
            assert search.status_code == 200
            assert search.json()["count"] == 1
            assert search.json()["results"][0]["code"] == "M25.561"

            # 9. Coder role cannot create sessions (403 Forbidden)
            coder_login = await client.post(
                "/v1/auth/login",
                json={"email": "coder@clinic.example", "password": "CoderPass123!"},
            )
            coder_headers = {"Authorization": f"Bearer {coder_login.json()['access_token']}"}
            forbidden = await client.post("/v1/sessions", json=body, headers=coder_headers)
            assert forbidden.status_code == 403

            # 10. Refresh token rotation & reuse detection
            refreshed = await client.post(
                "/v1/auth/refresh",
                json={"refresh_token": tokens["refresh_token"]},
            )
            assert refreshed.status_code == 200
            reused = await client.post(
                "/v1/auth/refresh",
                json={"refresh_token": tokens["refresh_token"]},
            )
            assert reused.status_code == 401

            assert any(e.action == "session.abandoned" for e in audit_repo.events)

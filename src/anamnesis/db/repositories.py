"""Async SQLAlchemy repositories mapping ORM rows strictly to frozen domain dataclasses."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.db.models import (
    AuditLogORM,
    CodeORM,
    CodeSetMemberORM,
    KeytermSetORM,
    RefreshTokenORM,
    SegmentORM,
    SessionORM,
    SessionPauseORM,
    UserORM,
)
from anamnesis.domain.enums import CodeSystem, Discipline, SessionStatus, SpeakerRole
from anamnesis.domain.errors import ConflictError, NotFoundError, StateTransitionError
from anamnesis.domain.ids import new_id
from anamnesis.domain.models import (
    AuditEvent,
    Code,
    CodeSearchHit,
    RefreshTokenRecord,
    Session,
    User,
)

_ABANDONABLE_STATUSES: frozenset[SessionStatus] = frozenset(
    {SessionStatus.SCHEDULED, SessionStatus.LIVE, SessionStatus.PAUSED}
)


def _to_user(row: UserORM) -> User:
    return User(
        id=row.id,
        email=row.email,
        password_hash=row.password_hash,
        role=row.role,
        discipline=row.discipline,
        is_active=row.is_active,
        created_at=row.created_at,
    )


def _to_refresh_token(row: RefreshTokenORM) -> RefreshTokenRecord:
    return RefreshTokenRecord(
        id=row.id,
        user_id=row.user_id,
        family_id=row.family_id,
        token_hash=row.token_hash,
        expires_at=row.expires_at,
        used_at=row.used_at,
        revoked_at=row.revoked_at,
        created_at=row.created_at,
    )


def _to_code(row: CodeORM) -> Code:
    return Code(
        code_system=row.code_system,
        code=row.code,
        label=row.label,
        inclusion=tuple(row.inclusion),
        parent_code=row.parent_code,
        is_billable=row.is_billable,
        is_timed=row.is_timed,
        unit_minutes=row.unit_minutes,
    )


def _to_session(row: SessionORM) -> Session:
    return Session(
        id=row.id,
        patient_id=row.patient_id,
        clinician_id=row.clinician_id,
        payer_id=row.payer_id,
        code_set_id=row.code_set_id,
        discipline=row.discipline,
        status=row.status,
        speaker_roles=dict(row.speaker_roles),
        audio_ms=row.audio_ms,
        consent_at=row.consent_at,
        started_at=row.started_at,
        ended_at=row.ended_at,
        finalized_at=row.finalized_at,
        dek_wrapped=row.dek_wrapped,
    )


class UserRepositoryProtocol(Protocol):
    async def get_by_id(self, user_id: UUID) -> User | None: ...
    async def get_by_email(self, email: str) -> User | None: ...
    async def update_password_hash(self, user_id: UUID, password_hash: str) -> None: ...


class SessionRepositoryProtocol(Protocol):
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
    ) -> Session: ...

    async def get_by_id(self, session_id: UUID) -> Session | None: ...

    async def record_consent(
        self,
        session_id: UUID,
        *,
        consent_at: datetime,
        payer_id: UUID | None = None,
    ) -> Session: ...

    async def abandon(
        self,
        session_id: UUID,
        *,
        ended_at: datetime,
    ) -> Session: ...


class CodeRepositoryProtocol(Protocol):
    async def search_lexical(
        self,
        query: str,
        *,
        code_system: CodeSystem | None = None,
        code_set_id: UUID | None = None,
        limit: int = 20,
    ) -> list[CodeSearchHit]: ...


class AuditRepositoryProtocol(Protocol):
    async def append(self, event: AuditEvent) -> None: ...


class UserRepository:
    """PostgreSQL-backed user repository."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def get_by_id(self, user_id: UUID) -> User | None:
        row = await self._db.get(UserORM, user_id)
        return _to_user(row) if row is not None else None

    async def get_by_email(self, email: str) -> User | None:
        stmt = select(UserORM).where(UserORM.email == email.strip().lower())
        result = await self._db.execute(stmt)
        row = result.scalar_one_or_none()
        return _to_user(row) if row is not None else None

    async def update_password_hash(self, user_id: UUID, password_hash: str) -> None:
        await self._db.execute(
            update(UserORM).where(UserORM.id == user_id).values(password_hash=password_hash)
        )


class RefreshTokenRepository:
    """PostgreSQL-backed single-use rotating refresh token store."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def create_token(
        self,
        *,
        token_id: UUID,
        user_id: UUID,
        family_id: UUID,
        token_hash: str,
        expires_at: datetime,
    ) -> RefreshTokenRecord:
        row = RefreshTokenORM(
            id=token_id,
            user_id=user_id,
            family_id=family_id,
            token_hash=token_hash,
            expires_at=expires_at,
        )
        self._db.add(row)
        await self._db.flush()
        return _to_refresh_token(row)

    async def get_by_hash(self, token_hash: str) -> RefreshTokenRecord | None:
        stmt = select(RefreshTokenORM).where(RefreshTokenORM.token_hash == token_hash)
        result = await self._db.execute(stmt)
        row = result.scalar_one_or_none()
        return _to_refresh_token(row) if row is not None else None

    async def mark_used(self, token_id: UUID, *, used_at: datetime) -> None:
        await self._db.execute(
            update(RefreshTokenORM).where(RefreshTokenORM.id == token_id).values(used_at=used_at)
        )

    async def revoke_family(self, family_id: UUID, *, revoked_at: datetime) -> int:
        result = await self._db.execute(
            update(RefreshTokenORM)
            .where(
                RefreshTokenORM.family_id == family_id,
                RefreshTokenORM.revoked_at.is_(None),
            )
            .values(revoked_at=revoked_at)
        )
        return int(result.rowcount or 0)  # type: ignore[attr-defined]


class SessionRepository:
    """PostgreSQL-backed clinical encounter session repository."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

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
        row = SessionORM(
            id=session_id,
            patient_id=patient_id,
            clinician_id=clinician_id,
            payer_id=payer_id,
            code_set_id=code_set_id,
            discipline=discipline,
            status=SessionStatus.SCHEDULED,
            dek_wrapped=dek_wrapped,
        )
        self._db.add(row)
        try:
            await self._db.flush()
        except IntegrityError as exc:
            msg = "Referenced patient, clinician, payer, or code set does not exist"
            raise ConflictError(msg) from exc
        return _to_session(row)

    async def get_by_id(self, session_id: UUID) -> Session | None:
        row = await self._db.get(SessionORM, session_id)
        return _to_session(row) if row is not None else None

    async def record_consent(
        self,
        session_id: UUID,
        *,
        consent_at: datetime,
        payer_id: UUID | None = None,
    ) -> Session:
        row = await self._db.get(SessionORM, session_id)
        if row is None:
            msg = f"Session {session_id} not found"
            raise NotFoundError(msg)
        if row.status not in {SessionStatus.SCHEDULED, SessionStatus.PAUSED}:
            msg = f"Cannot record consent when session status is '{row.status.value}'"
            raise StateTransitionError(msg)
        row.consent_at = consent_at
        if payer_id is not None:
            row.payer_id = payer_id
        try:
            await self._db.flush()
        except IntegrityError as exc:
            msg = "Invalid payer_id supplied while recording consent"
            raise ConflictError(msg) from exc
        return _to_session(row)

    async def abandon(
        self,
        session_id: UUID,
        *,
        ended_at: datetime,
    ) -> Session:
        row = await self._db.get(SessionORM, session_id)
        if row is None:
            msg = f"Session {session_id} not found"
            raise NotFoundError(msg)
        if row.status not in _ABANDONABLE_STATUSES:
            msg = f"Cannot abandon session in status '{row.status.value}'"
            raise StateTransitionError(msg)
        row.status = SessionStatus.ABANDONED
        row.ended_at = ended_at
        await self._db.flush()
        return _to_session(row)


class CodeRepository:
    """PostgreSQL GIN tsvector lexical search over ICD-10-CM and clean CPT codes."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def search_lexical(
        self,
        query: str,
        *,
        code_system: CodeSystem | None = None,
        code_set_id: UUID | None = None,
        limit: int = 20,
    ) -> list[CodeSearchHit]:
        cleaned = query.strip()
        if not cleaned:
            return []

        tsq = func.websearch_to_tsquery("english", cleaned)
        prefix_pattern = f"{cleaned.upper()}%"
        # Boost exact/prefix code matches above prose matches for fast clinician lookup
        prefix_boost = text(
            "CASE WHEN UPPER(codes.code) = :exact_code THEN 2.0 "
            "WHEN UPPER(codes.code) LIKE :prefix_pattern THEN 1.0 "
            "ELSE 0.0 END"
        ).bindparams(exact_code=cleaned.upper(), prefix_pattern=prefix_pattern)
        rank_expr = (func.ts_rank_cd(CodeORM.tsv, tsq) + prefix_boost).label("rank")

        stmt = select(CodeORM, rank_expr).where(
            CodeORM.is_billable.is_(True),
            (CodeORM.tsv.op("@@")(tsq)) | (func.upper(CodeORM.code).like(prefix_pattern)),
        )
        if code_system is not None:
            stmt = stmt.where(CodeORM.code_system == code_system)
        if code_set_id is not None:
            stmt = stmt.join(
                CodeSetMemberORM,
                (CodeSetMemberORM.code_system == CodeORM.code_system)
                & (CodeSetMemberORM.code == CodeORM.code),
            ).where(CodeSetMemberORM.code_set_id == code_set_id)

        stmt = stmt.order_by(rank_expr.desc(), CodeORM.code.asc()).limit(limit)
        result = await self._db.execute(stmt)
        return [
            CodeSearchHit(code=_to_code(code_row), rank=float(rank_val))
            for code_row, rank_val in result.all()
        ]


class AuditRepository:
    """Append-only compliance audit writer (UPDATE/DELETE revoked for anamnesis_app)."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def append(self, event: AuditEvent) -> None:
        row = AuditLogORM(
            actor_id=event.actor_id,
            action=event.action,
            entity_type=event.entity_type,
            entity_id=event.entity_id,
            payload=dict(event.payload),
            request_id=event.request_id,
            created_at=datetime.now(UTC),
        )
        self._db.add(row)
        await self._db.flush()


class GatewaySessionStoreProtocol(Protocol):
    """Transactional session, pause, keyterm, and encrypted segment persistence for Gateway."""

    async def load_for_gateway(
        self, session_id: UUID
    ) -> tuple[Session, tuple[str, ...], int] | None: ...

    async def activate_live(self, session_id: UUID, *, started_at: datetime) -> Session: ...

    async def pause_live(self, session_id: UUID, *, start_ms: int) -> None: ...

    async def resume_live(self, session_id: UUID, *, end_ms: int) -> None: ...

    async def save_speaker_roles(self, session_id: UUID, roles: dict[str, str]) -> None: ...

    async def save_final_segment(
        self,
        *,
        segment_id: UUID,
        session_id: UUID,
        seq: int,
        speaker: int,
        role: SpeakerRole,
        start_ms: int,
        end_ms: int,
        text_enc: bytes,
        text_redacted: str,
        asr_conf: float,
        audio_ms: int,
    ) -> UUID: ...

    async def end_session(self, session_id: UUID, *, audio_ms: int, ended_at: datetime) -> None: ...


class SqlGatewaySessionStore:
    """PostgreSQL implementation of `GatewaySessionStoreProtocol` using short transactions."""

    def __init__(self, session_factory: object) -> None:
        from sqlalchemy.ext.asyncio import async_sessionmaker

        self._factory: async_sessionmaker[AsyncSession] = session_factory  # type: ignore[assignment]

    async def load_for_gateway(
        self, session_id: UUID
    ) -> tuple[Session, tuple[str, ...], int] | None:
        async with self._factory() as db:
            row = await db.get(SessionORM, session_id)
            if row is None:
                return None
            kt_res = await db.execute(
                select(KeytermSetORM.terms).where(KeytermSetORM.code_set_id == row.code_set_id)
            )
            terms_row = kt_res.scalar_one_or_none()
            keyterms = tuple(terms_row) if terms_row else ()

            max_seq_res = await db.execute(
                select(func.coalesce(func.max(SegmentORM.seq), 0)).where(
                    SegmentORM.session_id == session_id
                )
            )
            max_seq = int(max_seq_res.scalar_one())
            return _to_session(row), keyterms, max_seq

    async def activate_live(self, session_id: UUID, *, started_at: datetime) -> Session:
        async with self._factory() as db, db.begin():
            row = await db.get(SessionORM, session_id)
            if row is None:
                msg = f"Session {session_id} not found"
                raise NotFoundError(msg)
            if row.consent_at is None or row.payer_id is None:
                msg = "Session requires explicit patient consent and payer_id before going live"
                raise StateTransitionError(msg)
            if row.status not in {
                SessionStatus.SCHEDULED,
                SessionStatus.LIVE,
                SessionStatus.PAUSED,
                SessionStatus.ENDED,
            }:
                msg = f"Cannot stream audio for session in status '{row.status.value}'"
                raise StateTransitionError(msg)
            # Gracefully close any other stale LIVE/PAUSED session owned by the same clinician so
            # starting a new encounter respects `one_live_session_per_clinician` cleanly.
            await db.execute(
                update(SessionORM)
                .where(
                    SessionORM.clinician_id == row.clinician_id,
                    SessionORM.id != session_id,
                    SessionORM.status.in_([SessionStatus.LIVE, SessionStatus.PAUSED]),
                )
                .values(status=SessionStatus.ENDED, ended_at=started_at)
            )
            row.status = SessionStatus.LIVE
            if row.started_at is None:
                row.started_at = started_at
            await db.flush()
            return _to_session(row)

    async def pause_live(self, session_id: UUID, *, start_ms: int) -> None:
        async with self._factory() as db, db.begin():
            row = await db.get(SessionORM, session_id)
            if row is not None and row.status == SessionStatus.LIVE:
                row.status = SessionStatus.PAUSED
                db.add(SessionPauseORM(id=new_id(), session_id=session_id, start_ms=start_ms))

    async def resume_live(self, session_id: UUID, *, end_ms: int) -> None:
        async with self._factory() as db, db.begin():
            row = await db.get(SessionORM, session_id)
            if row is not None and row.status == SessionStatus.PAUSED:
                row.status = SessionStatus.LIVE
                open_pause = (
                    await db.execute(
                        select(SessionPauseORM)
                        .where(
                            SessionPauseORM.session_id == session_id,
                            SessionPauseORM.end_ms.is_(None),
                        )
                        .order_by(SessionPauseORM.start_ms.desc())
                        .limit(1)
                    )
                ).scalar_one_or_none()
                if open_pause is not None:
                    open_pause.end_ms = max(end_ms, open_pause.start_ms + 1)

    async def save_speaker_roles(self, session_id: UUID, roles: dict[str, str]) -> None:
        async with self._factory() as db, db.begin():
            await db.execute(
                update(SessionORM).where(SessionORM.id == session_id).values(speaker_roles=roles)
            )

    async def save_final_segment(
        self,
        *,
        segment_id: UUID,
        session_id: UUID,
        seq: int,
        speaker: int,
        role: SpeakerRole,
        start_ms: int,
        end_ms: int,
        text_enc: bytes,
        text_redacted: str,
        asr_conf: float,
        audio_ms: int,
    ) -> UUID:
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        async with self._factory() as db, db.begin():
            stmt = (
                pg_insert(SegmentORM)
                .values(
                    id=segment_id,
                    session_id=session_id,
                    seq=seq,
                    speaker=speaker,
                    role=role,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text_enc=text_enc,
                    text_redacted=text_redacted,
                    asr_conf=asr_conf,
                )
                .on_conflict_do_nothing(constraint="uq_segments_session_seq")
                .returning(SegmentORM.id)
            )
            inserted_id = (await db.execute(stmt)).scalar_one_or_none()
            if inserted_id is None:
                existing_id = (
                    await db.execute(
                        select(SegmentORM.id).where(
                            SegmentORM.session_id == session_id,
                            SegmentORM.seq == seq,
                        )
                    )
                ).scalar_one()
                resolved_id: UUID = existing_id
            else:
                resolved_id = inserted_id

            await db.execute(
                update(SessionORM)
                .where(SessionORM.id == session_id, SessionORM.audio_ms < audio_ms)
                .values(audio_ms=audio_ms)
            )
            return resolved_id

    async def end_session(self, session_id: UUID, *, audio_ms: int, ended_at: datetime) -> None:
        async with self._factory() as db, db.begin():
            row = await db.get(SessionORM, session_id)
            if row is not None and row.status in {SessionStatus.LIVE, SessionStatus.PAUSED}:
                row.status = SessionStatus.ENDED
                row.audio_ms = max(row.audio_ms, audio_ms)
                row.ended_at = ended_at


__all__ = [
    "AuditRepository",
    "AuditRepositoryProtocol",
    "CodeRepository",
    "CodeRepositoryProtocol",
    "GatewaySessionStoreProtocol",
    "RefreshTokenRepository",
    "SessionRepository",
    "SessionRepositoryProtocol",
    "SqlGatewaySessionStore",
    "UserRepository",
    "UserRepositoryProtocol",
    "new_id",
]

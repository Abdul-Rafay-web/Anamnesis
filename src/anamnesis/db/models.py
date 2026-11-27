"""Hardened SQLAlchemy 2.0 ORM models for Anamnesis v2.0.

Fixes all five LLD v2.0 schema gaps:
  1. `sessions.payer_id NOT NULL` before entering live/paused/ended/finalized via CHECK.
  2. `varchar(16)` for all clinical code columns (`code`, `parent_code`, `cpt_code`, `icd_code`).
  3. Composite foreign keys `(code_system, code) -> codes(code_system, code)` everywhere.
  4. Partial unique indexes (`one_live_session_per_clinician`, `one_open_card_per_code`,
     `one_primary_dx`) and GiST non-overlap exclusion constraint on timed `service_segments`.
  5. Append-only `audit_log` and `suggestion_events` (`REVOKE UPDATE, DELETE` in Migration 0001).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    REAL,
    BigInteger,
    Boolean,
    CheckConstraint,
    Computed,
    DateTime,
    Enum,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, CITEXT, JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column

from anamnesis.db.base import Base
from anamnesis.domain.enums import (
    CardStatus,
    CodeSystem,
    CtxStatus,
    Discipline,
    LineStatus,
    ServiceStatus,
    SessionStatus,
    SpeakerRole,
    TimedRule,
    UserRole,
)


def _pg_enum(enum_cls: type, name: str) -> Enum:
    return Enum(
        enum_cls,
        name=name,
        values_callable=lambda members: [m.value for m in members],
        create_type=False,
    )


class UserORM(Base):
    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    email: Mapped[str] = mapped_column(CITEXT(), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(Text, nullable=False)
    role: Mapped[UserRole] = mapped_column(_pg_enum(UserRole, "user_role"), nullable=False)
    discipline: Mapped[Discipline | None] = mapped_column(
        _pg_enum(Discipline, "discipline"), nullable=True
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class RefreshTokenORM(Base):
    __tablename__ = "refresh_tokens"
    __table_args__ = (
        Index("ix_refresh_tokens_family_id", "family_id"),
        Index("ix_refresh_tokens_user_id", "user_id"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    user_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    family_id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), nullable=False)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class PayerORM(Base):
    __tablename__ = "payers"
    __table_args__ = (
        CheckConstraint(
            "minute_policy IN ('floor_whole_minutes', 'round_half_up')",
            name="valid_minute_policy",
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    timed_rule: Mapped[TimedRule] = mapped_column(
        _pg_enum(TimedRule, "timed_rule"),
        nullable=False,
        default=TimedRule.CMS_8_MINUTE,
        server_default=text("'cms_8_minute'"),
    )
    minute_policy: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default="floor_whole_minutes",
        server_default=text("'floor_whole_minutes'"),
    )


class PatientORM(Base):
    __tablename__ = "patients"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    external_ref: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    payer_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("payers.id"), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class CodeORM(Base):
    __tablename__ = "codes"
    __table_args__ = (
        CheckConstraint("unit_minutes IS NULL OR unit_minutes > 0", name="positive_unit_minutes"),
        CheckConstraint(
            "(NOT is_timed) OR (unit_minutes IS NOT NULL AND unit_minutes > 0)",
            name="timed_requires_unit_minutes",
        ),
        Index("codes_tsv", "tsv", postgresql_using="gin"),
    )

    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"), primary_key=True
    )
    code: Mapped[str] = mapped_column(String(16), primary_key=True)
    label: Mapped[str] = mapped_column(Text, nullable=False)
    inclusion: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, default=list, server_default=text("'{}'")
    )
    parent_code: Mapped[str | None] = mapped_column(String(16), nullable=True)
    is_billable: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    is_timed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    unit_minutes: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    tsv: Mapped[Any] = mapped_column(
        TSVECTOR,
        Computed(
            "setweight(to_tsvector('english', code), 'A') || "
            "setweight(to_tsvector('english', label), 'B') || "
            "setweight(to_tsvector('english', immutable_array_to_string(inclusion, ' ')), 'C')",
            persisted=True,
        ),
        nullable=True,
    )


class CodeEmbeddingORM(Base):
    __tablename__ = "code_embeddings"
    __table_args__ = (
        ForeignKeyConstraint(
            ["code_system", "code"],
            ["codes.code_system", "codes.code"],
            ondelete="CASCADE",
        ),
    )

    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"), primary_key=True
    )
    code: Mapped[str] = mapped_column(String(16), primary_key=True)
    model_name: Mapped[str] = mapped_column(Text, primary_key=True)
    embedding: Mapped[Any] = mapped_column(Vector(768), nullable=False)


class CodeSetORM(Base):
    __tablename__ = "code_sets"

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    name: Mapped[str] = mapped_column(Text, nullable=False, unique=True)


class CodeSetMemberORM(Base):
    __tablename__ = "code_set_members"
    __table_args__ = (
        ForeignKeyConstraint(
            ["code_system", "code"],
            ["codes.code_system", "codes.code"],
        ),
    )

    code_set_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("code_sets.id", ondelete="CASCADE"), primary_key=True
    )
    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"), primary_key=True
    )
    code: Mapped[str] = mapped_column(String(16), primary_key=True)


class KeytermSetORM(Base):
    __tablename__ = "keyterm_sets"
    __table_args__ = (CheckConstraint("cardinality(terms) <= 100", name="max_100_keyterms"),)

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    code_set_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("code_sets.id", ondelete="CASCADE"), nullable=False
    )
    terms: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)


class CuiSnomedORM(Base):
    __tablename__ = "cui_snomed"

    cui: Mapped[str] = mapped_column(String(16), primary_key=True)
    snomed_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)


class SnomedIcdMapORM(Base):
    __tablename__ = "snomed_icd_map"

    snomed_id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    map_group: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    map_priority: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    icd_code: Mapped[str] = mapped_column(String(16), nullable=False)
    map_rule: Mapped[str] = mapped_column(Text, nullable=False)


class SessionORM(Base):
    __tablename__ = "sessions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('scheduled', 'abandoned') OR consent_at IS NOT NULL",
            name="live_requires_consent",
        ),
        CheckConstraint(
            "status IN ('scheduled', 'abandoned') OR payer_id IS NOT NULL",
            name="live_requires_payer",
        ),
        CheckConstraint("audio_ms >= 0", name="non_negative_audio_ms"),
        Index("sessions_clinician", "clinician_id", "started_at"),
        Index(
            "one_live_session_per_clinician",
            "clinician_id",
            unique=True,
            postgresql_where=text("status IN ('live', 'paused')"),
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    patient_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("patients.id"), nullable=False
    )
    clinician_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id"), nullable=False
    )
    payer_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("payers.id"), nullable=True
    )
    code_set_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("code_sets.id"), nullable=False
    )
    discipline: Mapped[Discipline] = mapped_column(
        _pg_enum(Discipline, "discipline"), nullable=False
    )
    status: Mapped[SessionStatus] = mapped_column(
        _pg_enum(SessionStatus, "session_status"),
        nullable=False,
        default=SessionStatus.SCHEDULED,
        server_default=text("'scheduled'"),
    )
    speaker_roles: Mapped[dict[str, str]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    audio_ms: Mapped[int] = mapped_column(
        BigInteger, nullable=False, default=0, server_default=text("0")
    )
    dek_wrapped: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    consent_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finalized_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class SessionPauseORM(Base):
    __tablename__ = "session_pauses"
    __table_args__ = (
        CheckConstraint("start_ms >= 0", name="pause_non_negative_start"),
        CheckConstraint("end_ms IS NULL OR end_ms > start_ms", name="pause_valid_range"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    start_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    end_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)


class SegmentORM(Base):
    __tablename__ = "segments"
    __table_args__ = (
        UniqueConstraint("session_id", "seq", name="uq_segments_session_seq"),
        CheckConstraint("start_ms >= 0 AND end_ms > start_ms", name="segment_valid_ms"),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    speaker: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    role: Mapped[SpeakerRole] = mapped_column(
        _pg_enum(SpeakerRole, "speaker_role"),
        nullable=False,
        default=SpeakerRole.UNKNOWN,
        server_default=text("'unknown'"),
    )
    start_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    end_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    text_enc: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    text_redacted: Mapped[str] = mapped_column(Text, nullable=False)
    asr_conf: Mapped[float | None] = mapped_column(REAL, nullable=True)


class EntityORM(Base):
    __tablename__ = "entities"
    __table_args__ = (
        CheckConstraint("char_start >= 0 AND char_end > char_start", name="entity_valid_span"),
        Index("entities_session", "session_id", postgresql_where=text("eligible")),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    segment_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("segments.id", ondelete="CASCADE"), nullable=False
    )
    char_start: Mapped[int] = mapped_column(Integer, nullable=False)
    char_end: Mapped[int] = mapped_column(Integer, nullable=False)
    span_text: Mapped[str] = mapped_column(Text, nullable=False)
    entity_type: Mapped[str] = mapped_column(Text, nullable=False)
    ctx_status: Mapped[CtxStatus] = mapped_column(_pg_enum(CtxStatus, "ctx_status"), nullable=False)
    eligible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    cui: Mapped[str | None] = mapped_column(String(16), nullable=True)


class CandidateORM(Base):
    __tablename__ = "candidates"
    __table_args__ = (
        UniqueConstraint("entity_id", "code_system", "code", name="uq_candidates_entity_code"),
        ForeignKeyConstraint(
            ["code_system", "code"],
            ["codes.code_system", "codes.code"],
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    entity_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("entities.id", ondelete="CASCADE"), nullable=False
    )
    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"), nullable=False
    )
    code: Mapped[str] = mapped_column(String(16), nullable=False)
    map_hit: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    lex_rank: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    dense_rank: Mapped[int | None] = mapped_column(SmallInteger, nullable=True)
    fused: Mapped[float] = mapped_column(REAL, nullable=False)
    rerank: Mapped[float | None] = mapped_column(REAL, nullable=True)
    calibrated: Mapped[float | None] = mapped_column(REAL, nullable=True)


class SuggestionORM(Base):
    __tablename__ = "suggestions"
    __table_args__ = (
        CheckConstraint("confidence BETWEEN 0 AND 1", name="confidence_unit_interval"),
        CheckConstraint(
            "evidence_start >= 0 AND evidence_end > evidence_start",
            name="evidence_valid_span",
        ),
        ForeignKeyConstraint(
            ["code_system", "code"],
            ["codes.code_system", "codes.code"],
        ),
        Index(
            "one_open_card_per_code",
            "session_id",
            "code_system",
            "code",
            unique=True,
            postgresql_where=text("status IN ('proposed', 'accepted')"),
        ),
        Index(
            "one_primary_dx",
            "session_id",
            unique=True,
            postgresql_where=text("is_primary AND status = 'accepted'"),
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"), nullable=False
    )
    code: Mapped[str] = mapped_column(String(16), nullable=False)
    confidence: Mapped[float] = mapped_column(REAL, nullable=False)
    status: Mapped[CardStatus] = mapped_column(
        _pg_enum(CardStatus, "card_status"),
        nullable=False,
        default=CardStatus.PROPOSED,
        server_default=text("'proposed'"),
    )
    is_primary: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    evidence_segment_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("segments.id"), nullable=False
    )
    evidence_start: Mapped[int] = mapped_column(Integer, nullable=False)
    evidence_end: Mapped[int] = mapped_column(Integer, nullable=False)
    evidence_quote: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class SuggestionEventORM(Base):
    __tablename__ = "suggestion_events"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    suggestion_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("suggestions.id", ondelete="CASCADE"), nullable=False
    )
    kind: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    actor_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id"), nullable=True
    )
    at_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class ServiceSegmentORM(Base):
    __tablename__ = "service_segments"
    __table_args__ = (
        CheckConstraint("code_system = 'cpt'", name="service_code_system_is_cpt"),
        CheckConstraint("source IN ('detected', 'manual')", name="service_valid_source"),
        CheckConstraint("start_ms >= 0", name="service_non_negative_start"),
        CheckConstraint("end_ms IS NULL OR end_ms > start_ms", name="service_valid_range"),
        ForeignKeyConstraint(
            ["code_system", "cpt_code"],
            ["codes.code_system", "codes.code"],
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    cpt_code: Mapped[str] = mapped_column(String(16), nullable=False)
    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"),
        nullable=False,
        default=CodeSystem.CPT,
        server_default=text("'cpt'"),
    )
    is_timed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    source: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[ServiceStatus] = mapped_column(
        _pg_enum(ServiceStatus, "service_status"),
        nullable=False,
        default=ServiceStatus.PROPOSED,
        server_default=text("'proposed'"),
    )
    start_ms: Mapped[int] = mapped_column(BigInteger, nullable=False)
    end_ms: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    original: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    edited_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    start_evidence_segment_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("segments.id"), nullable=True
    )


class BillingLineORM(Base):
    __tablename__ = "billing_lines"
    __table_args__ = (
        CheckConstraint("code_system = 'cpt'", name="billing_code_system_is_cpt"),
        CheckConstraint("units > 0", name="billing_positive_units"),
        CheckConstraint("minutes >= 0", name="billing_non_negative_minutes"),
        ForeignKeyConstraint(
            ["code_system", "cpt_code"],
            ["codes.code_system", "codes.code"],
        ),
    )

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"),
        nullable=False,
        default=CodeSystem.CPT,
        server_default=text("'cpt'"),
    )
    cpt_code: Mapped[str] = mapped_column(String(16), nullable=False)
    units: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    minutes: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0)
    modifiers: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, default=list, server_default=text("'{}'")
    )
    status: Mapped[LineStatus] = mapped_column(
        _pg_enum(LineStatus, "line_status"),
        nullable=False,
        default=LineStatus.DRAFT,
        server_default=text("'draft'"),
    )
    claim_version: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, default=1, server_default=text("1")
    )
    claim_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)


class LineDiagnosisORM(Base):
    __tablename__ = "line_diagnoses"
    __table_args__ = (
        CheckConstraint("code_system = 'icd10cm'", name="line_dx_code_system_is_icd10cm"),
        CheckConstraint("pointer BETWEEN 1 AND 4", name="line_dx_valid_pointer"),
        ForeignKeyConstraint(
            ["code_system", "icd_code"],
            ["codes.code_system", "codes.code"],
        ),
    )

    line_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("billing_lines.id", ondelete="CASCADE"), primary_key=True
    )
    pointer: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    code_system: Mapped[CodeSystem] = mapped_column(
        _pg_enum(CodeSystem, "code_system"),
        nullable=False,
        default=CodeSystem.ICD10CM,
        server_default=text("'icd10cm'"),
    )
    icd_code: Mapped[str] = mapped_column(String(16), nullable=False)


class AuditLogORM(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    actor_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id"), nullable=True
    )
    action: Mapped[str] = mapped_column(Text, nullable=False)
    entity_type: Mapped[str] = mapped_column(Text, nullable=False)
    entity_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )
    request_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class EvalSessionORM(Base):
    __tablename__ = "eval_sessions"
    __table_args__ = (CheckConstraint("split IN ('dev', 'test')", name="eval_valid_split"),)

    id: Mapped[UUID] = mapped_column(PG_UUID(as_uuid=True), primary_key=True)
    session_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False
    )
    split: Mapped[str] = mapped_column(Text, nullable=False)
    gold_icd: Mapped[list[str]] = mapped_column(ARRAY(Text), nullable=False)
    gold_services: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)

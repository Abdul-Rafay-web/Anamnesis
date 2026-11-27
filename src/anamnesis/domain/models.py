"""Pure, immutable domain dataclasses detached from SQLAlchemy ORM state."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from uuid import UUID

from anamnesis.domain.enums import (
    CodeSystem,
    Discipline,
    MinutePolicy,
    SessionStatus,
    TimedRule,
    UserRole,
)


@dataclass(frozen=True, slots=True)
class User:
    """Clinician, assistant, coder, or administrator account."""

    id: UUID
    email: str
    password_hash: str
    role: UserRole
    discipline: Discipline | None
    is_active: bool
    created_at: datetime


@dataclass(frozen=True, slots=True)
class AuthenticatedPrincipal:
    """Verified identity extracted from a short-lived JWT access token."""

    user_id: UUID
    role: UserRole
    discipline: Discipline | None
    token_jti: str


@dataclass(frozen=True, slots=True)
class RefreshTokenRecord:
    """Stored metadata for a single-use rotating refresh token."""

    id: UUID
    user_id: UUID
    family_id: UUID
    token_hash: str
    expires_at: datetime
    used_at: datetime | None
    revoked_at: datetime | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Payer:
    """Insurance payer with explicit timed-unit and minute-rounding policies."""

    id: UUID
    name: str
    timed_rule: TimedRule
    minute_policy: MinutePolicy


@dataclass(frozen=True, slots=True)
class Patient:
    """Pseudonymized patient record referencing an external clinic identifier."""

    id: UUID
    external_ref: str
    payer_id: UUID | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Code:
    """Clinical code entry (ICD-10-CM diagnosis or copyright-clean CPT procedure)."""

    code_system: CodeSystem
    code: str
    label: str
    inclusion: tuple[str, ...] = ()
    parent_code: str | None = None
    is_billable: bool = True
    is_timed: bool = False
    unit_minutes: int | None = None


@dataclass(frozen=True, slots=True)
class CodeSearchHit:
    """Ranked lexical search match returned by /v1/codes/search."""

    code: Code
    rank: float


@dataclass(frozen=True, slots=True)
class Session:
    """Clinical encounter session with strict consent, payer, and lifecycle invariants."""

    id: UUID
    patient_id: UUID
    clinician_id: UUID
    payer_id: UUID | None
    code_set_id: UUID
    discipline: Discipline
    status: SessionStatus
    speaker_roles: dict[str, str] = field(default_factory=dict)
    audio_ms: int = 0
    consent_at: datetime | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    finalized_at: datetime | None = None
    dek_wrapped: bytes | None = None


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Append-only compliance audit trail entry."""

    actor_id: UUID | None
    action: str
    entity_type: str
    entity_id: UUID | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None

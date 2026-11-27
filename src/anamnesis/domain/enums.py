"""Canonical domain enumerations aligned 1:1 with PostgreSQL ENUM types."""

from __future__ import annotations

from enum import StrEnum


class UserRole(StrEnum):
    """Least-privilege application roles."""

    ADMIN = "admin"
    CLINICIAN = "clinician"
    ASSISTANT = "assistant"
    CODER = "coder"


class Discipline(StrEnum):
    """Clinical therapy or medical discipline governing billing modifiers."""

    PT = "pt"
    OT = "ot"
    SLP = "slp"
    PHYSICIAN = "physician"


class CodeSystem(StrEnum):
    """Supported clinical coding vocabularies."""

    ICD10CM = "icd10cm"
    CPT = "cpt"


class TimedRule(StrEnum):
    """Payer unit-allocation policy for timed 15-minute therapy services."""

    CMS_8_MINUTE = "cms_8_minute"
    AMA_MIDPOINT = "ama_midpoint"


class MinutePolicy(StrEnum):
    """Exact millisecond-to-minute conversion policy before unit allocation."""

    FLOOR_WHOLE_MINUTES = "floor_whole_minutes"
    ROUND_HALF_UP = "round_half_up"


class SessionStatus(StrEnum):
    """Lifecycle states of a clinical visit session."""

    SCHEDULED = "scheduled"
    LIVE = "live"
    PAUSED = "paused"
    ENDED = "ended"
    FINALIZED = "finalized"
    ABANDONED = "abandoned"


class SpeakerRole(StrEnum):
    """Diarized speaker role within a clinical encounter."""

    CLINICIAN = "clinician"
    PATIENT = "patient"
    OTHER = "other"
    UNKNOWN = "unknown"


class CtxStatus(StrEnum):
    """Clinical assertion status resolved by ConText / clause polarity."""

    AFFIRMED = "affirmed"
    NEGATED = "negated"
    QUERIED = "queried"
    UNCERTAIN = "uncertain"
    HYPOTHETICAL = "hypothetical"
    HISTORICAL = "historical"


class CardStatus(StrEnum):
    """Lifecycle state of an emitted diagnosis or procedure suggestion card."""

    PROPOSED = "proposed"
    ACCEPTED = "accepted"
    DECLINED = "declined"
    RETRACTED = "retracted"
    SUPERSEDED = "superseded"
    UNREVIEWED = "unreviewed"


class ServiceStatus(StrEnum):
    """Lifecycle state of a therapy service timer segment."""

    PROPOSED = "proposed"
    RUNNING = "running"
    CLOSED = "closed"
    VOIDED = "voided"


class LineStatus(StrEnum):
    """Lifecycle state of a generated billing claim line."""

    DRAFT = "draft"
    FINAL = "final"
    SUPERSEDED = "superseded"

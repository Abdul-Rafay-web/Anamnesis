"""PostgreSQL GiST-backed therapy service ledger, live preview, and versioned finalize."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from sqlalchemy import func, insert, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from anamnesis.billing.ncci import (
    NcciConflictWarning,
    build_diagnosis_pointers,
    check_ncci_conflicts,
    compute_claim_capsule_hash,
    modifiers_for_discipline,
)
from anamnesis.billing.rules import (
    BILLING_ENGINE_VERSION,
    MsInterval,
    ServiceSliceInput,
    compute_billing_allocation,
)
from anamnesis.db.models import (
    AuditLogORM,
    BillingLineORM,
    CodeORM,
    LineDiagnosisORM,
    PayerORM,
    ServiceSegmentORM,
    SessionORM,
    SessionPauseORM,
    SuggestionORM,
)
from anamnesis.domain.enums import (
    CardStatus,
    CodeSystem,
    Discipline,
    LineStatus,
    MinutePolicy,
    ServiceStatus,
    SessionStatus,
    TimedRule,
)
from anamnesis.domain.errors import ConflictError, NotFoundError, ValidationError
from anamnesis.domain.ids import new_id


@dataclass(frozen=True, slots=True)
class ServiceSegmentRecord:
    id: UUID
    session_id: UUID
    cpt_code: str
    is_timed: bool
    source: str
    status: ServiceStatus
    start_ms: int
    end_ms: int | None
    original: dict[str, Any] | None
    edited_reason: str | None


@dataclass(frozen=True, slots=True)
class PreviewLineItem:
    cpt_code: str
    is_timed: bool
    minutes: int
    units: int
    modifiers: tuple[str, ...]
    diagnosis_pointers: tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class LiveBillingPreview:
    """Ethical live billing preview (confirmed minutes & units ONLY — zero nudges)."""

    session_id: UUID
    discipline: Discipline
    timed_rule: TimedRule
    minute_policy: MinutePolicy
    engine_version: str
    total_timed_minutes: int
    total_timed_units: int
    lines: tuple[PreviewLineItem, ...]
    ncci_warnings: tuple[NcciConflictWarning, ...]
    tie_broken_codes: tuple[str, ...]
    active_services: tuple[ServiceSegmentRecord, ...]


def _to_service_record(row: ServiceSegmentORM) -> ServiceSegmentRecord:
    return ServiceSegmentRecord(
        id=row.id,
        session_id=row.session_id,
        cpt_code=row.cpt_code,
        is_timed=row.is_timed,
        source=row.source,
        status=row.status,
        start_ms=row.start_ms,
        end_ms=row.end_ms,
        original=dict(row.original) if row.original is not None else None,
        edited_reason=row.edited_reason,
    )


class ServiceLedgerRepository:
    """Transactional service timer ledger + immutable versioned claim finalizer."""

    def __init__(self, db: AsyncSession) -> None:
        self._db = db

    async def _require_cpt(self, cpt_code: str) -> bool:
        row = (
            await self._db.execute(
                select(CodeORM.is_timed).where(
                    CodeORM.code_system == CodeSystem.CPT,
                    CodeORM.code == cpt_code,
                )
            )
        ).one_or_none()
        if row is None:
            msg = f"CPT code '{cpt_code}' does not exist in clean catalog"
            raise NotFoundError(msg)
        return bool(row[0])

    async def start_service(
        self,
        *,
        session_id: UUID,
        cpt_code: str,
        start_ms: int,
        source: Literal["detected", "manual"] = "manual",
        evidence_segment_id: UUID | None = None,
    ) -> ServiceSegmentRecord:
        """Start a service timer, atomically closing any running timed timer at `start_ms`."""
        if start_ms < 0:
            msg = f"start_ms must be >= 0, got {start_ms}"
            raise ValidationError(msg)

        is_timed = await self._require_cpt(cpt_code)

        if is_timed:
            # Atomic handoff: close any currently RUNNING timed service at `start_ms`!
            running_rows = (
                (
                    await self._db.execute(
                        select(ServiceSegmentORM).where(
                            ServiceSegmentORM.session_id == session_id,
                            ServiceSegmentORM.is_timed.is_(True),
                            ServiceSegmentORM.status == ServiceStatus.RUNNING,
                        )
                    )
                )
                .scalars()
                .all()
            )

            for run_row in running_rows:
                if start_ms <= run_row.start_ms:
                    msg = (
                        f"New timed service start_ms ({start_ms}) must be > running "
                        f"service {run_row.cpt_code} start_ms ({run_row.start_ms})"
                    )
                    raise ConflictError(msg)
                run_row.end_ms = start_ms
                run_row.status = ServiceStatus.CLOSED
            if running_rows:
                await self._db.flush()

        new_row = ServiceSegmentORM(
            id=new_id(),
            session_id=session_id,
            cpt_code=cpt_code,
            code_system=CodeSystem.CPT,
            is_timed=is_timed,
            source=source,
            status=ServiceStatus.RUNNING if is_timed else ServiceStatus.CLOSED,
            start_ms=start_ms,
            end_ms=None if is_timed else start_ms + 1,
            start_evidence_segment_id=evidence_segment_id,
        )
        self._db.add(new_row)
        try:
            await self._db.flush()
        except IntegrityError as exc:
            msg = "Timed service interval overlaps an existing timed service (GiST exclusion)"
            raise ConflictError(msg) from exc

        return _to_service_record(new_row)

    async def stop_service(
        self,
        *,
        session_id: UUID,
        service_id: UUID,
        end_ms: int,
    ) -> ServiceSegmentRecord:
        row = await self._db.get(ServiceSegmentORM, service_id)
        if row is None or row.session_id != session_id:
            msg = f"Service segment {service_id} not found"
            raise NotFoundError(msg)
        if end_ms <= row.start_ms:
            msg = f"end_ms ({end_ms}) must be > start_ms ({row.start_ms})"
            raise ValidationError(msg)

        row.end_ms = end_ms
        row.status = ServiceStatus.CLOSED
        try:
            await self._db.flush()
        except IntegrityError as exc:
            msg = "Closing service interval violates non-overlap GiST constraint"
            raise ConflictError(msg) from exc
        return _to_service_record(row)

    async def edit_service(
        self,
        *,
        session_id: UUID,
        service_id: UUID,
        start_ms: int,
        end_ms: int | None,
        reason: str,
    ) -> ServiceSegmentRecord:
        cleaned_reason = reason.strip()
        if len(cleaned_reason) < 3:
            msg = "Editing service bounds requires a non-empty audit reason (>= 3 chars)"
            raise ValidationError(msg)
        if start_ms < 0 or (end_ms is not None and end_ms <= start_ms):
            msg = f"Invalid edited bounds [{start_ms}, {end_ms})"
            raise ValidationError(msg)

        row = await self._db.get(ServiceSegmentORM, service_id)
        if row is None or row.session_id != session_id:
            msg = f"Service segment {service_id} not found"
            raise NotFoundError(msg)

        if row.original is None:
            row.original = {"start_ms": row.start_ms, "end_ms": row.end_ms}
        row.start_ms = start_ms
        row.end_ms = end_ms
        row.edited_reason = cleaned_reason
        if end_ms is not None and row.status == ServiceStatus.RUNNING:
            row.status = ServiceStatus.CLOSED

        try:
            await self._db.flush()
        except IntegrityError as exc:
            msg = "Edited service interval overlaps another timed service (GiST exclusion)"
            raise ConflictError(msg) from exc
        return _to_service_record(row)

    async def void_service(
        self,
        *,
        session_id: UUID,
        service_id: UUID,
        reason: str,
    ) -> ServiceSegmentRecord:
        row = await self._db.get(ServiceSegmentORM, service_id)
        if row is None or row.session_id != session_id:
            msg = f"Service segment {service_id} not found"
            raise NotFoundError(msg)
        row.status = ServiceStatus.VOIDED
        row.edited_reason = reason.strip() or "voided"
        await self._db.flush()
        return _to_service_record(row)

    async def _load_preferred_tie_codes(self, session_id: UUID) -> tuple[str, ...]:
        tie_pref_row = (
            await self._db.execute(
                select(AuditLogORM.payload)
                .where(
                    AuditLogORM.entity_type == "session",
                    AuditLogORM.entity_id == session_id,
                    AuditLogORM.action == "billing.tie_preference_set",
                )
                .order_by(AuditLogORM.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if isinstance(tie_pref_row, dict) and isinstance(
            tie_pref_row.get("preferred_tie_codes"), list
        ):
            return tuple(str(c) for c in tie_pref_row["preferred_tie_codes"])
        return ()

    async def compute_preview(
        self,
        session_id: UUID,
        *,
        as_of_ms: int | None = None,
    ) -> LiveBillingPreview:
        sess_row = await self._db.get(SessionORM, session_id)
        if sess_row is None:
            msg = f"Session {session_id} not found"
            raise NotFoundError(msg)

        timed_rule = TimedRule.CMS_8_MINUTE
        minute_policy = MinutePolicy.FLOOR_WHOLE_MINUTES
        if sess_row.payer_id is not None:
            payer_row = await self._db.get(PayerORM, sess_row.payer_id)
            if payer_row is not None:
                timed_rule = payer_row.timed_rule
                minute_policy = MinutePolicy(payer_row.minute_policy)

        effective_now_ms = as_of_ms if as_of_ms is not None else int(sess_row.audio_ms)

        svc_rows = (
            (
                await self._db.execute(
                    select(ServiceSegmentORM)
                    .where(
                        ServiceSegmentORM.session_id == session_id,
                        ServiceSegmentORM.status.in_([ServiceStatus.RUNNING, ServiceStatus.CLOSED]),
                    )
                    .order_by(ServiceSegmentORM.start_ms.asc())
                )
            )
            .scalars()
            .all()
        )

        pause_rows = (
            (
                await self._db.execute(
                    select(SessionPauseORM)
                    .where(SessionPauseORM.session_id == session_id)
                    .order_by(SessionPauseORM.start_ms.asc())
                )
            )
            .scalars()
            .all()
        )

        dx_rows = (
            await self._db.execute(
                select(
                    SuggestionORM.code,
                    SuggestionORM.is_primary,
                    SuggestionORM.confidence,
                ).where(
                    SuggestionORM.session_id == session_id,
                    SuggestionORM.code_system == CodeSystem.ICD10CM,
                    SuggestionORM.status == CardStatus.ACCEPTED,
                )
            )
        ).all()

        slice_inputs: list[ServiceSliceInput] = []
        for s_row in svc_rows:
            resolved_end = (
                s_row.end_ms if s_row.end_ms is not None else max(s_row.start_ms, effective_now_ms)
            )
            slice_inputs.append(
                ServiceSliceInput(
                    cpt_code=s_row.cpt_code,
                    is_timed=s_row.is_timed,
                    start_ms=s_row.start_ms,
                    end_ms=resolved_end,
                )
            )

        pauses: list[MsInterval] = []
        for p_row in pause_rows:
            p_end = (
                p_row.end_ms if p_row.end_ms is not None else max(p_row.start_ms, effective_now_ms)
            )
            if p_end > p_row.start_ms:
                pauses.append(MsInterval(p_row.start_ms, p_end))

        # Check if clinician set an explicit CMS tie-break preference order in audit_log
        preferred_tie_codes = await self._load_preferred_tie_codes(session_id)

        alloc = compute_billing_allocation(
            slice_inputs,
            pauses=pauses,
            timed_rule=timed_rule,
            minute_policy=minute_policy,
            preferred_tie_codes=preferred_tie_codes,
        )
        mods = tuple(modifiers_for_discipline(sess_row.discipline))
        pointers = tuple(
            build_diagnosis_pointers([(str(r[0]), bool(r[1]), float(r[2])) for r in dx_rows])
        )
        warnings = tuple(check_ncci_conflicts([s_row.cpt_code for s_row in svc_rows]))

        preview_lines = tuple(
            PreviewLineItem(
                cpt_code=ln.cpt_code,
                is_timed=ln.is_timed,
                minutes=ln.minutes,
                units=ln.units,
                modifiers=mods,
                diagnosis_pointers=pointers,
            )
            for ln in alloc.lines
        )

        return LiveBillingPreview(
            session_id=session_id,
            discipline=sess_row.discipline,
            timed_rule=timed_rule,
            minute_policy=minute_policy,
            engine_version=alloc.engine_version,
            total_timed_minutes=alloc.total_timed_minutes,
            total_timed_units=alloc.total_timed_units,
            lines=preview_lines,
            ncci_warnings=warnings,
            tie_broken_codes=alloc.tie_broken_codes,
            active_services=tuple(_to_service_record(r) for r in svc_rows),
        )

    async def finalize_claim(
        self,
        session_id: UUID,
        *,
        clinician_attestation: bool,
        as_of_ms: int | None = None,
    ) -> dict[str, Any]:
        """Freeze session billing into an immutable versioned Claim Time-Capsule + SHA-256."""
        if not clinician_attestation:
            msg = "Clinician attestation is mandatory to finalize a claim"
            raise ValidationError(msg)

        sess_row = await self._db.get(SessionORM, session_id)
        if sess_row is None:
            msg = f"Session {session_id} not found"
            raise NotFoundError(msg)

        close_ms = as_of_ms if as_of_ms is not None else int(sess_row.audio_ms)

        # Auto-close any open running timers & open pauses at `close_ms`
        running_svcs = (
            (
                await self._db.execute(
                    select(ServiceSegmentORM).where(
                        ServiceSegmentORM.session_id == session_id,
                        ServiceSegmentORM.status == ServiceStatus.RUNNING,
                    )
                )
            )
            .scalars()
            .all()
        )
        for rs in running_svcs:
            rs.end_ms = max(rs.start_ms + 1, close_ms)
            rs.status = ServiceStatus.CLOSED

        open_pauses = (
            (
                await self._db.execute(
                    select(SessionPauseORM).where(
                        SessionPauseORM.session_id == session_id,
                        SessionPauseORM.end_ms.is_(None),
                    )
                )
            )
            .scalars()
            .all()
        )
        for op in open_pauses:
            op.end_ms = max(op.start_ms + 1, close_ms)

        await self._db.flush()

        preview = await self.compute_preview(session_id, as_of_ms=close_ms)

        # Supersede any prior finalized claim version (never overwrite in place!)
        prev_ver = int(
            (
                await self._db.execute(
                    select(func.coalesce(func.max(BillingLineORM.claim_version), 0)).where(
                        BillingLineORM.session_id == session_id
                    )
                )
            ).scalar_one()
        )
        new_version = prev_ver + 1
        if prev_ver > 0:
            await self._db.execute(
                update(BillingLineORM)
                .where(
                    BillingLineORM.session_id == session_id,
                    BillingLineORM.status == LineStatus.FINAL,
                )
                .values(status=LineStatus.SUPERSEDED)
            )

        pause_rows = (
            (
                await self._db.execute(
                    select(SessionPauseORM)
                    .where(SessionPauseORM.session_id == session_id)
                    .order_by(SessionPauseORM.start_ms.asc())
                )
            )
            .scalars()
            .all()
        )

        capsule: dict[str, Any] = {
            "session_id": str(session_id),
            "claim_version": new_version,
            "engine_version": BILLING_ENGINE_VERSION,
            "discipline": preview.discipline.value,
            "timed_rule": preview.timed_rule.value,
            "minute_policy": preview.minute_policy.value,
            "total_timed_minutes": preview.total_timed_minutes,
            "total_timed_units": preview.total_timed_units,
            "diagnoses": [
                {"pointer": ptr, "icd_code": icd}
                for ptr, icd in (preview.lines[0].diagnosis_pointers if preview.lines else ())
            ],
            "services": [
                {
                    "id": str(s.id),
                    "cpt_code": s.cpt_code,
                    "is_timed": s.is_timed,
                    "start_ms": s.start_ms,
                    "end_ms": s.end_ms if s.end_ms is not None else close_ms,
                }
                for s in preview.active_services
            ],
            "pauses": [
                {
                    "start_ms": p.start_ms,
                    "end_ms": p.end_ms if p.end_ms is not None else close_ms,
                }
                for p in pause_rows
                if (p.end_ms if p.end_ms is not None else close_ms) > p.start_ms
            ],
            "lines": [
                {
                    "cpt_code": ln.cpt_code,
                    "is_timed": ln.is_timed,
                    "minutes": ln.minutes,
                    "units": ln.units,
                    "modifiers": list(ln.modifiers),
                    "pointers": [ptr for ptr, _ in ln.diagnosis_pointers],
                }
                for ln in preview.lines
            ],
            "ncci_warnings": [
                {
                    "column1_code": w.column1_code,
                    "column2_code": w.column2_code,
                    "modifier_indicator": w.modifier_indicator,
                    "severity": w.severity,
                    "explanation": w.explanation,
                }
                for w in preview.ncci_warnings
            ],
        }
        preferred_tie_codes = await self._load_preferred_tie_codes(session_id)
        if preferred_tie_codes:
            capsule["preferred_tie_codes"] = list(preferred_tie_codes)
        claim_hash = compute_claim_capsule_hash(capsule)
        capsule["claim_hash"] = claim_hash

        # Persist immutable BillingLineORM + LineDiagnosisORM rows
        for ln in preview.lines:
            line_id = new_id()
            await self._db.execute(
                insert(BillingLineORM).values(
                    id=line_id,
                    session_id=session_id,
                    code_system=CodeSystem.CPT,
                    cpt_code=ln.cpt_code,
                    units=ln.units,
                    minutes=ln.minutes,
                    modifiers=list(ln.modifiers),
                    status=LineStatus.FINAL,
                    claim_version=new_version,
                    claim_hash=claim_hash,
                )
            )
            for ptr, icd_code in ln.diagnosis_pointers:
                await self._db.execute(
                    insert(LineDiagnosisORM).values(
                        line_id=line_id,
                        pointer=ptr,
                        code_system=CodeSystem.ICD10CM,
                        icd_code=icd_code,
                    )
                )

        now_utc = datetime.now(UTC)
        sess_row.status = SessionStatus.FINALIZED
        sess_row.audio_ms = max(sess_row.audio_ms, close_ms)
        if sess_row.ended_at is None:
            sess_row.ended_at = now_utc
        sess_row.finalized_at = now_utc
        await self._db.flush()
        return capsule

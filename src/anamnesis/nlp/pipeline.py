"""Phase 4 unified fast-path clinical NLP pipeline wired to `ShardConsumer`.

Executes strictly off the `asyncio` event loop via `InferenceExecutor.run_cpu`
(Safeguard #1) and records stage durations in Prometheus `NLP_STEP_SECONDS`:
  1. Session-consistent HMAC PHI redaction (`SessionPhiRedactor`)
  2. Single-pass clinical + conversational + bilingual NER (`FastClinicalNERExtractor`)
  3. Clause-scoped `ConText` assertion & eligibility (`resolve_turn_entities`)
  4. Clause-aware `PendingQuestionsBuffer` Q&A resolution (Safeguard #6)
  5. 2-turn `apply_two_turn_corrections` laterality/site morphing & late negation
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy import delete, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.db.models import EntityORM, SegmentORM, SessionORM
from anamnesis.domain.enums import SpeakerRole
from anamnesis.domain.ids import new_id
from anamnesis.nlp.context_rules import ResolvedEntity, resolve_turn_entities
from anamnesis.nlp.corrections import CorrectionEvent, apply_two_turn_corrections
from anamnesis.nlp.ner import FastClinicalNERExtractor, NERExtractor, split_into_clauses
from anamnesis.nlp.pending import (
    DEFAULT_MAX_PENDING_TURNS,
    DEFAULT_PENDING_TIMEOUT_MS,
    PendingQuestionsBuffer,
)
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.observability.metrics import NLP_STEP_SECONDS
from anamnesis.security.crypto import EnvelopeCipher
from anamnesis.streaming.consumer import (
    HydratedSegment,
    ProcessorOutput,
)
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.session_state import RollingSegment, SessionStateSnapshot


@dataclass(frozen=True, slots=True)
class TurnNlpOutput:
    """Detailed synchronous result of running Phase 4 NLP on one turn."""

    redacted_text: str
    turn_entities: list[ResolvedEntity]
    resolved_pending_entities: list[ResolvedEntity]
    corrections: list[CorrectionEvent]
    updated_state: SessionStateSnapshot


class EntityPersistenceProtocol(Protocol):
    """Optional DB persistence for redacted segment text and extracted `entities`."""

    async def load_session_dek(self, session_id: UUID) -> bytes | None: ...

    async def persist_turn_artifacts(
        self,
        *,
        session_id: UUID,
        segment_id: UUID,
        redacted_text: str,
        entities: list[ResolvedEntity],
    ) -> None: ...


class SqlEntityPersistence:
    """PostgreSQL writer persisting redacted segment text and `EntityORM` rows."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        cipher: EnvelopeCipher,
    ) -> None:
        self._factory = session_factory
        self._cipher = cipher

    async def load_session_dek(self, session_id: UUID) -> bytes | None:
        async with self._factory() as db:
            wrapped = (
                await db.execute(select(SessionORM.dek_wrapped).where(SessionORM.id == session_id))
            ).scalar_one_or_none()
            if wrapped is None:
                return None
            return self._cipher.unwrap_dek(bytes(wrapped), session_id=session_id)

    async def persist_turn_artifacts(
        self,
        *,
        session_id: UUID,
        segment_id: UUID,
        redacted_text: str,
        entities: list[ResolvedEntity],
    ) -> None:
        async with self._factory() as db, db.begin():
            await db.execute(
                update(SegmentORM)
                .where(SegmentORM.id == segment_id, SegmentORM.session_id == session_id)
                .values(text_redacted=redacted_text)
            )
            # Idempotently replace entities for this segment_id on replay/rewind
            await db.execute(
                delete(EntityORM).where(
                    EntityORM.session_id == session_id,
                    EntityORM.segment_id == segment_id,
                )
            )
            own_ents = [e for e in entities if e.segment_id == str(segment_id)]
            if own_ents:
                rows = [
                    {
                        "id": new_id(),
                        "session_id": session_id,
                        "segment_id": segment_id,
                        "char_start": e.char_start,
                        "char_end": max(e.char_start + 1, e.char_end),
                        "span_text": e.span_text,
                        "entity_type": e.label,
                        "ctx_status": e.ctx_status,
                        "eligible": e.eligible,
                        "cui": None,
                    }
                    for e in own_ents
                ]
                await db.execute(insert(EntityORM).values(rows))


def _fallback_dek_for_session(session_id: UUID) -> bytes:
    """Deterministic 32-byte fallback key when running pure zero-DB tests."""
    return hashlib.sha256(b"anamnesis-fallback-dek:" + session_id.bytes).digest()


def run_phase4_turn_sync(
    *,
    segment: HydratedSegment,
    state: SessionStateSnapshot,
    session_dek: bytes,
    redactor: SessionPhiRedactor,
    ner: NERExtractor,
    fence_token: int,
    quiet_mode: bool,
    pending_timeout_ms: int = DEFAULT_PENDING_TIMEOUT_MS,
    max_pending_turns: int = DEFAULT_MAX_PENDING_TURNS,
) -> TurnNlpOutput:
    """Pure synchronous fast-path NLP pass (safe to execute inside `InferenceExecutor`)."""
    effective_role_str = state.speaker_roles.get(str(segment.speaker), segment.role)
    try:
        speaker_role = SpeakerRole(effective_role_str)
    except ValueError:
        speaker_role = SpeakerRole.UNKNOWN

    # 1. Redact
    t0 = time.perf_counter()
    redacted_res = redactor.redact_sync(
        segment.text_redacted,
        session_id=segment.session_id,
        session_dek=session_dek,
    )
    clean_text = redacted_res.redacted_text
    NLP_STEP_SECONDS.labels(step="redact").observe(time.perf_counter() - t0)

    # 2. NER + Clause splitting
    t1 = time.perf_counter()
    clauses = split_into_clauses(clean_text)
    qualified = ner.extract_qualified(clean_text)
    NLP_STEP_SECONDS.labels(step="ner").observe(time.perf_counter() - t1)

    # 3. Within-turn Clause ConText
    t2 = time.perf_counter()
    seg_id_str = str(segment.segment_id)
    turn_entities = resolve_turn_entities(
        segment_id=seg_id_str,
        text=clean_text,
        speaker_role=speaker_role,
        qualified_spans=qualified,
        clauses=clauses,
    )

    # 4. Cross-turn Pending Questions & 2-Turn Self-Corrections
    pending_buf = PendingQuestionsBuffer.from_serialized(
        state.pending_questions,
        timeout_ms=pending_timeout_ms,
        max_turns=max_pending_turns,
    )
    resolved_from_pending: list[ResolvedEntity] = []
    corrections: list[CorrectionEvent] = []
    updated_recent = state.recent_segments

    if speaker_role == SpeakerRole.CLINICIAN:
        resolved_from_pending.extend(pending_buf.expire(segment.start_ms))
        pending_buf.add_clinician_questions(
            segment_id=seg_id_str,
            end_ms=segment.end_ms,
            queried_entities=turn_entities,
        )
    elif speaker_role == SpeakerRole.PATIENT:
        resolved_from_pending.extend(
            pending_buf.resolve_on_patient_turn(
                patient_segment_id=seg_id_str,
                patient_start_ms=segment.start_ms,
                patient_text=clean_text,
                patient_entities=turn_entities,
            )
        )
        updated_recent, turn_entities, corrections = apply_two_turn_corrections(
            current_segment_id=seg_id_str,
            current_text=clean_text,
            current_entities=turn_entities,
            recent_segments=updated_recent,
        )
    else:
        resolved_from_pending.extend(pending_buf.expire(segment.start_ms))

    NLP_STEP_SECONDS.labels(step="context").observe(time.perf_counter() - t2)

    all_turn_serialized = [e.to_dict() for e in (*turn_entities, *resolved_from_pending)]
    base_state = SessionStateSnapshot(
        session_id=state.session_id,
        last_processed_seq=state.last_processed_seq,
        fence_token=fence_token,
        quiet_mode=quiet_mode,
        speaker_roles=dict(state.speaker_roles),
        recent_segments=updated_recent,
        pending_questions=pending_buf.to_serialized(),
        active_cards=dict(state.active_cards),
        running_services=list(state.running_services),
    )
    next_state = base_state.append_segment(
        RollingSegment(
            segment_id=seg_id_str,
            seq=segment.seq,
            speaker=segment.speaker,
            role=speaker_role.value,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            text_redacted=clean_text,
            entities=all_turn_serialized,
        ),
        fence_token=fence_token,
        quiet_mode=quiet_mode,
    )

    return TurnNlpOutput(
        redacted_text=clean_text,
        turn_entities=turn_entities,
        resolved_pending_entities=resolved_from_pending,
        corrections=corrections,
        updated_state=next_state,
    )


class FastClinicalNlpProcessor:
    """Production Phase 4 `SegmentProcessorProtocol` running on `InferenceExecutor`."""

    def __init__(
        self,
        executor: InferenceExecutor,
        *,
        redactor: SessionPhiRedactor | None = None,
        ner: NERExtractor | None = None,
        persistence: EntityPersistenceProtocol | None = None,
        pending_timeout_ms: int = DEFAULT_PENDING_TIMEOUT_MS,
        max_pending_turns: int = DEFAULT_MAX_PENDING_TURNS,
    ) -> None:
        self._executor = executor
        self._redactor = redactor or SessionPhiRedactor()
        self._ner = ner or FastClinicalNERExtractor()
        self._persistence = persistence
        self._pending_timeout_ms = pending_timeout_ms
        self._max_pending_turns = max_pending_turns

    async def process_segment(
        self,
        segment: HydratedSegment,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
        quiet_mode: bool,
    ) -> ProcessorOutput:
        dek: bytes | None = None
        if self._persistence is not None:
            dek = await self._persistence.load_session_dek(segment.session_id)
        effective_dek = dek if dek is not None else _fallback_dek_for_session(segment.session_id)

        # Also sync placeholders to Redis when async Redis is configured on redactor
        redacted_async = await self._redactor.redact_async(
            segment.text_redacted,
            session_id=segment.session_id,
            session_dek=effective_dek,
        )
        pre_redacted_seg = HydratedSegment(
            segment_id=segment.segment_id,
            session_id=segment.session_id,
            seq=segment.seq,
            speaker=segment.speaker,
            role=segment.role,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            text_redacted=redacted_async.redacted_text,
        )

        nlp_out = await self._executor.run_cpu(
            run_phase4_turn_sync,
            segment=pre_redacted_seg,
            state=state,
            session_dek=effective_dek,
            redactor=self._redactor,
            ner=self._ner,
            fence_token=fence_token,
            quiet_mode=quiet_mode,
            pending_timeout_ms=self._pending_timeout_ms,
            max_pending_turns=self._max_pending_turns,
        )

        all_resolved = [*nlp_out.turn_entities, *nlp_out.resolved_pending_entities]
        if self._persistence is not None:
            await self._persistence.persist_turn_artifacts(
                session_id=segment.session_id,
                segment_id=segment.segment_id,
                redacted_text=nlp_out.redacted_text,
                entities=all_resolved,
            )

        outbox_events: list[tuple[str, dict[str, Any]]] = []
        eligible_items = [e.to_dict() for e in all_resolved if e.eligible]
        worth_items = [e.to_dict() for e in all_resolved if e.worth_checking]

        if eligible_items or (not quiet_mode and all_resolved):
            outbox_events.append(
                (
                    f"nlp_ents:{segment.seq}",
                    {
                        "type": "nlp.entities_resolved",
                        "seq": segment.seq,
                        "segment_id": str(segment.segment_id),
                        "eligible_entities": eligible_items,
                        "worth_checking": worth_items,
                    },
                )
            )

        for idx, corr in enumerate(nlp_out.corrections):
            outbox_events.append(
                (
                    f"nlp_corr:{segment.seq}:{idx}",
                    {
                        "type": "nlp.finding_corrected",
                        "kind": corr.kind,
                        "target_segment_id": corr.target_segment_id,
                        "canonical": corr.canonical,
                        "old_body_site": corr.old_body_site,
                        "new_body_site": corr.new_body_site,
                        "old_laterality": corr.old_laterality,
                        "new_laterality": corr.new_laterality,
                    },
                )
            )

        return ProcessorOutput(
            updated_state=nlp_out.updated_state,
            outbox_events=tuple(outbox_events),
        )

    async def reprocess_rewound_window(
        self,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
    ) -> ProcessorOutput:
        """Re-run NER + ConText + PendingQuestions across all 12 turns after role flip!"""
        session_uuid = UUID(state.session_id)
        dek: bytes | None = None
        if self._persistence is not None:
            dek = await self._persistence.load_session_dek(session_uuid)
        effective_dek = dek if dek is not None else _fallback_dek_for_session(session_uuid)

        def _rewind_sync() -> SessionStateSnapshot:
            fresh = SessionStateSnapshot(
                session_id=state.session_id,
                fence_token=fence_token,
                quiet_mode=state.quiet_mode,
                speaker_roles=dict(state.speaker_roles),
                active_cards=dict(state.active_cards),
                running_services=list(state.running_services),
            )
            for seg in state.recent_segments:
                hydrated = HydratedSegment(
                    segment_id=UUID(seg.segment_id),
                    session_id=session_uuid,
                    seq=seg.seq,
                    speaker=seg.speaker,
                    role=seg.role,
                    start_ms=seg.start_ms,
                    end_ms=seg.end_ms,
                    text_redacted=seg.text_redacted,
                )
                res = run_phase4_turn_sync(
                    segment=hydrated,
                    state=fresh,
                    session_dek=effective_dek,
                    redactor=self._redactor,
                    ner=self._ner,
                    fence_token=fence_token,
                    quiet_mode=state.quiet_mode,
                    pending_timeout_ms=self._pending_timeout_ms,
                    max_pending_turns=self._max_pending_turns,
                )
                fresh = res.updated_state
            return fresh

        rebuilt = await self._executor.run_cpu(_rewind_sync)
        dedup = f"rewind:{rebuilt.last_processed_seq}:{sorted(rebuilt.speaker_roles.items())}"
        return ProcessorOutput(
            updated_state=rebuilt,
            outbox_events=(
                (
                    dedup,
                    {
                        "type": "speaker.window_reprocessed",
                        "rewound_turns": len(rebuilt.recent_segments),
                        "speaker_roles": dict(rebuilt.speaker_roles),
                    },
                ),
            ),
        )

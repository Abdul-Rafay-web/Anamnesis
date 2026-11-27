"""Phase 4 + Phase 5 unified clinical NLP, hybrid retrieval, calibration, and card emitter.

Executes CPU-bound inference strictly off the `asyncio` event loop via
`InferenceExecutor.run_cpu` (Safeguard #1) and holds proposed cards in the non-blocking
`StabilityHoldHeap` (Safeguard #2) instead of calling `asyncio.sleep(0.8)`:
  1. Session-consistent HMAC PHI redaction (`SessionPhiRedactor`)
  2. Single-pass clinical + conversational + bilingual NER (`FastClinicalNERExtractor`)
  3. Clause-scoped `ConText` assertion & eligibility (`resolve_turn_entities`)
  4. Clause-aware `PendingQuestionsBuffer` Q&A resolution (Safeguard #6)
  5. 2-turn `apply_two_turn_corrections` laterality/site morphing & late negation
  6. Phase 5 (for `eligible == True` findings):
     - SapBERT 768-D concept linking with L1 LRU + L2 Redis cache (`ConceptLinker`)
     - Single-CTE PostgreSQL Map + GIN FTS + `pgvector` HNSW RRF (`PostgresHybridRetriever`)
     - Deterministic ICD-10 hierarchy & laterality pruning (`prune_hierarchy_and_laterality`)
     - Batched top-25 cross-encoder reranking + 2-stage calibration (`rerank` + `calibration`)
     - Non-blocking 800ms `StabilityHoldHeap` scheduling & `O(1)` self-correction cancellation!
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

from sqlalchemy import delete, insert, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from anamnesis.config import EmitSettings
from anamnesis.db.models import (
    EntityORM,
    SegmentORM,
    SessionORM,
    SuggestionEventORM,
    SuggestionORM,
)
from anamnesis.domain.enums import CardStatus, CodeSystem, SpeakerRole
from anamnesis.domain.ids import new_id
from anamnesis.nlp.calibration import (
    ProbabilityCalibrator,
    TemperatureScaledSigmoidCalibrator,
)
from anamnesis.nlp.context_rules import ResolvedEntity, resolve_turn_entities
from anamnesis.nlp.corrections import CorrectionEvent, apply_two_turn_corrections
from anamnesis.nlp.emit import (
    CandidateProposal,
    EmitAction,
    HeldCardItem,
    StabilityHoldHeap,
    TrackedCardState,
    card_state_key,
    decide_card_action,
    handle_contradiction_on_active_cards,
)
from anamnesis.nlp.hierarchy import prune_hierarchy_and_laterality
from anamnesis.nlp.link import ConceptLinker
from anamnesis.nlp.ner import FastClinicalNERExtractor, NERExtractor, split_into_clauses
from anamnesis.nlp.pending import (
    DEFAULT_MAX_PENDING_TURNS,
    DEFAULT_PENDING_TIMEOUT_MS,
    PendingQuestionsBuffer,
)
from anamnesis.nlp.redact import SessionPhiRedactor
from anamnesis.nlp.rerank import BatchedCrossEncoderReranker
from anamnesis.nlp.retrieve import HybridRetrieverProtocol
from anamnesis.nlp.services import detect_clinician_service_boundary
from anamnesis.observability.metrics import CARDS_TOTAL, NLP_STEP_SECONDS
from anamnesis.security.crypto import EnvelopeCipher
from anamnesis.streaming.consumer import HydratedSegment, ProcessorOutput
from anamnesis.streaming.executor import InferenceExecutor
from anamnesis.streaming.session_state import RollingSegment, SessionStateSnapshot


def _monotonic_ms() -> int:
    return time.monotonic_ns() // 1_000_000


@dataclass(frozen=True, slots=True)
class TurnNlpOutput:
    """Detailed synchronous result of running Phase 4 NLP on one turn."""

    redacted_text: str
    turn_entities: list[ResolvedEntity]
    resolved_pending_entities: list[ResolvedEntity]
    corrections: list[CorrectionEvent]
    updated_state: SessionStateSnapshot


class EntityPersistenceProtocol(Protocol):
    """DB persistence for session context, redacted text, `entities`, and `suggestions`."""

    async def load_session_context(self, session_id: UUID) -> tuple[bytes | None, UUID | None]: ...

    async def persist_turn_artifacts(
        self,
        *,
        session_id: UUID,
        segment_id: UUID,
        redacted_text: str,
        entities: list[ResolvedEntity],
    ) -> None: ...

    async def persist_matured_card(
        self,
        *,
        session_id: UUID,
        card: TrackedCardState,
        action: EmitAction,
        superseded_card_id: UUID | None = None,
    ) -> UUID: ...


class SqlEntityPersistence:
    """PostgreSQL writer persisting redacted segment text, `entities`, and `suggestions`."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        cipher: EnvelopeCipher,
    ) -> None:
        self._factory = session_factory
        self._cipher = cipher

    async def load_session_context(self, session_id: UUID) -> tuple[bytes | None, UUID | None]:
        async with self._factory() as db:
            row = (
                await db.execute(
                    select(SessionORM.dek_wrapped, SessionORM.code_set_id).where(
                        SessionORM.id == session_id
                    )
                )
            ).one_or_none()
            if row is None:
                return None, None
            wrapped, code_set_id = row[0], row[1]
            dek = (
                self._cipher.unwrap_dek(bytes(wrapped), session_id=session_id)
                if wrapped is not None
                else None
            )
            return dek, code_set_id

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

    async def persist_matured_card(
        self,
        *,
        session_id: UUID,
        card: TrackedCardState,
        action: EmitAction,
        superseded_card_id: UUID | None = None,
    ) -> UUID:
        card_uuid = UUID(card.suggestion_id)
        ev_seg_uuid = UUID(card.evidence_segment_id)
        code_sys = CodeSystem(card.code_system)
        card_status = CardStatus(card.status)

        async with self._factory() as db, db.begin():
            if superseded_card_id is not None:
                await db.execute(
                    update(SuggestionORM)
                    .where(SuggestionORM.id == superseded_card_id)
                    .values(status=CardStatus.SUPERSEDED)
                )
                await db.execute(
                    insert(SuggestionEventORM).values(
                        suggestion_id=superseded_card_id,
                        kind="superseded",
                        payload={"by": card.code},
                        at_ms=card.shown_at_ms,
                    )
                )

            existing = (
                await db.execute(
                    select(SuggestionORM.id).where(
                        SuggestionORM.session_id == session_id,
                        SuggestionORM.code_system == code_sys,
                        SuggestionORM.code == card.code,
                        SuggestionORM.status.in_([CardStatus.PROPOSED, CardStatus.ACCEPTED]),
                    )
                )
            ).scalar_one_or_none()

            if existing is not None:
                resolved_id: UUID = existing
                await db.execute(
                    update(SuggestionORM)
                    .where(SuggestionORM.id == resolved_id)
                    .values(
                        confidence=card.confidence,
                        evidence_segment_id=ev_seg_uuid,
                        evidence_start=card.evidence_start,
                        evidence_end=max(card.evidence_start + 1, card.evidence_end),
                        evidence_quote=card.evidence_quote,
                    )
                )
            else:
                resolved_id = card_uuid
                stmt = (
                    pg_insert(SuggestionORM)
                    .values(
                        id=resolved_id,
                        session_id=session_id,
                        code_system=code_sys,
                        code=card.code,
                        confidence=card.confidence,
                        status=card_status,
                        is_primary=False,
                        evidence_segment_id=ev_seg_uuid,
                        evidence_start=card.evidence_start,
                        evidence_end=max(card.evidence_start + 1, card.evidence_end),
                        evidence_quote=card.evidence_quote,
                    )
                    .on_conflict_do_nothing()
                )
                await db.execute(stmt)

            await db.execute(
                insert(SuggestionEventORM).values(
                    suggestion_id=resolved_id,
                    kind=action.value,
                    payload={"confidence": card.confidence, "check_this": card.check_this},
                    at_ms=card.shown_at_ms,
                )
            )
            return resolved_id


def _fallback_dek_for_session(session_id: UUID) -> bytes:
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

    t0 = time.perf_counter()
    redacted_res = redactor.redact_sync(
        segment.text_redacted,
        session_id=segment.session_id,
        session_dek=session_dek,
    )
    clean_text = redacted_res.redacted_text
    NLP_STEP_SECONDS.labels(step="redact").observe(time.perf_counter() - t0)

    t1 = time.perf_counter()
    clauses = split_into_clauses(clean_text)
    qualified = ner.extract_qualified(clean_text)
    NLP_STEP_SECONDS.labels(step="ner").observe(time.perf_counter() - t1)

    t2 = time.perf_counter()
    seg_id_str = str(segment.segment_id)
    turn_entities = resolve_turn_entities(
        segment_id=seg_id_str,
        text=clean_text,
        speaker_role=speaker_role,
        qualified_spans=qualified,
        clauses=clauses,
    )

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
    """Production Phase 4 + Phase 5 `SegmentProcessorProtocol` with non-blocking hold heap."""

    def __init__(
        self,
        executor: InferenceExecutor,
        *,
        redactor: SessionPhiRedactor | None = None,
        ner: NERExtractor | None = None,
        persistence: EntityPersistenceProtocol | None = None,
        linker: ConceptLinker | None = None,
        retriever: HybridRetrieverProtocol | None = None,
        reranker: BatchedCrossEncoderReranker | None = None,
        calibrator: ProbabilityCalibrator | None = None,
        emit_settings: EmitSettings | None = None,
        stability_heap: StabilityHoldHeap | None = None,
        pending_timeout_ms: int = DEFAULT_PENDING_TIMEOUT_MS,
        max_pending_turns: int = DEFAULT_MAX_PENDING_TURNS,
    ) -> None:
        self._executor = executor
        self._redactor = redactor or SessionPhiRedactor()
        self._ner = ner or FastClinicalNERExtractor()
        self._persistence = persistence
        self._linker = linker or ConceptLinker()
        self._retriever = retriever
        self._reranker = reranker or BatchedCrossEncoderReranker(executor)
        self._calibrator = calibrator or TemperatureScaledSigmoidCalibrator()
        self._emit_cfg = emit_settings or EmitSettings()
        self._heap = stability_heap or StabilityHoldHeap(hold_ms=self._emit_cfg.stability_hold_ms)
        self._pending_timeout_ms = pending_timeout_ms
        self._max_pending_turns = max_pending_turns

    @property
    def stability_heap(self) -> StabilityHoldHeap:
        return self._heap

    def next_timer_deadline_ms(self) -> int | None:
        return self._heap.next_fire_at_ms()

    async def process_segment(
        self,
        segment: HydratedSegment,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
        quiet_mode: bool,
    ) -> ProcessorOutput:
        dek: bytes | None = None
        code_set_id: UUID | None = None
        if self._persistence is not None:
            dek, code_set_id = await self._persistence.load_session_context(segment.session_id)
        effective_dek = dek if dek is not None else _fallback_dek_for_session(segment.session_id)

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
        active_cards = dict(nlp_out.updated_state.active_cards)
        session_id_str = str(segment.session_id)

        # 1. Handle self-corrections & late negations in O(1) on both heap & active cards!
        morphed_entities_to_retrieve: list[ResolvedEntity] = []
        for idx, corr in enumerate(nlp_out.corrections):
            # Cancel any pending 800ms heap entry BEFORE it ever reaches the screen!
            self._heap.cancel_by_concept(session_id_str, corr.canonical)

            # Update already-emitted cards (retract proposed, sticky-flag accepted!)
            contradictions = handle_contradiction_on_active_cards(
                active_cards,
                canonical_concept=corr.canonical,
            )
            for c_act, c_card in contradictions:
                outbox_events.append(
                    (
                        f"card_contra:{segment.seq}:{c_card.code}:{c_act.value}",
                        {
                            "type": f"card.{c_act.value}",
                            "suggestion_id": c_card.suggestion_id,
                            "code": c_card.code,
                            "status": c_card.status,
                            "check_this": c_card.check_this,
                        },
                    )
                )

            if corr.kind == "mutate_qualifier":
                # Locate morphed entity from rolling window so Phase 5 retrieves new side
                for rseg in nlp_out.updated_state.recent_segments:
                    if rseg.segment_id == corr.target_segment_id:
                        for raw_e in rseg.entities:
                            parsed_e = ResolvedEntity.from_dict(raw_e)
                            if parsed_e.eligible and parsed_e.canonical == corr.canonical:
                                morphed_entities_to_retrieve.append(parsed_e)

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

        # 2. Phase 5 Hybrid Retrieval -> Prune -> Rerank -> Calibrate -> Min-Heap Hold
        if self._retriever is not None:
            now_mono_ms = _monotonic_ms()
            eligible_findings = [
                e
                for e in (*all_resolved, *morphed_entities_to_retrieve)
                if e.eligible and e.label in {"PROBLEM", "SYMPTOM"}
            ]
            for ent in eligible_findings:
                t_ret = time.perf_counter()
                linked = await self._linker.link_entity(
                    ent,
                    segment_text=nlp_out.redacted_text,
                )
                candidates = await self._retriever.retrieve_candidates(
                    linked,
                    code_system=CodeSystem.ICD10CM,
                    code_set_id=code_set_id,
                    top_k=25,
                )
                NLP_STEP_SECONDS.labels(step="retrieve").observe(time.perf_counter() - t_ret)
                if not candidates:
                    continue

                pruned = prune_hierarchy_and_laterality(
                    candidates,
                    spoken_laterality=ent.laterality,
                )
                reranked = await self._reranker.rerank(linked, pruned)
                calibrated = self._calibrator.calibrate_candidates(reranked)
                if not calibrated:
                    continue

                top = calibrated[0]
                ev_quote = ent.span_text
                # Locate evidence quote from original turn or rolling segment
                for rseg in nlp_out.updated_state.recent_segments:
                    if rseg.segment_id == ent.segment_id:
                        ev_quote = rseg.text_redacted
                        break

                proposal = CandidateProposal(
                    session_id=session_id_str,
                    code_system=top.candidate.code_system,
                    code=top.candidate.code,
                    label=top.candidate.label,
                    calibrated_prob=top.calibrated_prob,
                    evidence_segment_id=ent.segment_id,
                    evidence_start=ent.char_start,
                    evidence_end=max(ent.char_start + 1, ent.char_end),
                    evidence_quote=ev_quote,
                    canonical_concept=ent.canonical,
                    body_site=ent.body_site,
                    laterality=ent.laterality,
                )
                decision = decide_card_action(
                    active_cards,
                    proposal,
                    self._emit_cfg,
                    now_ms=now_mono_ms,
                    quiet_mode=quiet_mode,
                )
                if decision.action != EmitAction.NONE:
                    # Push to O(1) min-heap stability hold — NEVER sleep on stream!
                    self._heap.push(
                        decision,
                        now_ms=now_mono_ms,
                        fence_token=fence_token,
                    )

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

        # 3. Phase 6 Clinician-Turn-Gated Service Boundary Proposals (Safeguard #1)
        effective_role_str = state.speaker_roles.get(str(segment.speaker), segment.role)
        if effective_role_str == SpeakerRole.CLINICIAN.value:
            prev_txt = state.recent_segments[-1].text_redacted if state.recent_segments else ""
            running_cpt = (
                str(state.running_services[-1].get("cpt_code")) if state.running_services else None
            )
            from anamnesis.domain.enums import Discipline

            svc_proposals = detect_clinician_service_boundary(
                speaker_role=SpeakerRole.CLINICIAN,
                discipline=Discipline.PT,
                segment_id=str(segment.segment_id),
                segment_start_ms=segment.start_ms,
                text=nlp_out.redacted_text,
                previous_text=prev_txt,
                running_cpt_code=running_cpt,
            )
            for s_idx, s_prop in enumerate(svc_proposals):
                outbox_events.append(
                    (
                        f"svc_prop:{segment.seq}:{s_idx}",
                        {
                            "type": f"service.{s_prop.kind}",
                            "cpt_code": s_prop.cpt_code,
                            "label": s_prop.label,
                            "is_timed": s_prop.is_timed,
                            "timestamp_ms": s_prop.timestamp_ms,
                            "evidence_segment_id": s_prop.evidence_segment_id,
                            "evidence_quote": s_prop.evidence_quote,
                        },
                    )
                )

        final_state = SessionStateSnapshot(
            session_id=nlp_out.updated_state.session_id,
            last_processed_seq=nlp_out.updated_state.last_processed_seq,
            fence_token=fence_token,
            quiet_mode=quiet_mode,
            speaker_roles=dict(nlp_out.updated_state.speaker_roles),
            recent_segments=nlp_out.updated_state.recent_segments,
            pending_questions=list(nlp_out.updated_state.pending_questions),
            active_cards=active_cards,
            running_services=list(nlp_out.updated_state.running_services),
        )
        return ProcessorOutput(
            updated_state=final_state,
            outbox_events=tuple(outbox_events),
        )

    async def flush_due_cards(
        self,
        *,
        now_ms: int | None = None,
    ) -> list[tuple[UUID, int, str, dict[str, Any], TrackedCardState]]:
        """Pop all matured 800ms stability-hold cards, persist to DB, and return outbox tuples."""
        current_ms = _monotonic_ms() if now_ms is None else now_ms
        matured: list[HeldCardItem] = self._heap.pop_due(current_ms)
        emitted: list[tuple[UUID, int, str, dict[str, Any], TrackedCardState]] = []

        for item in matured:
            dec = item.decision
            prop = dec.proposal
            sess_uuid = UUID(prop.session_id)
            target_status = (
                CardStatus.UNREVIEWED.value
                if dec.action == EmitAction.QUEUE
                else (
                    dec.target_card.status
                    if dec.action == EmitAction.UPDATE and dec.target_card is not None
                    else CardStatus.PROPOSED.value
                )
            )
            suggestion_uuid_str = (
                dec.target_card.suggestion_id
                if dec.action == EmitAction.UPDATE and dec.target_card is not None
                else str(new_id())
            )
            tracked = TrackedCardState(
                suggestion_id=suggestion_uuid_str,
                code_system=prop.code_system.value,
                code=prop.code,
                label=prop.label,
                confidence=prop.calibrated_prob,
                status=target_status,
                evidence_segment_id=prop.evidence_segment_id,
                evidence_start=prop.evidence_start,
                evidence_end=prop.evidence_end,
                evidence_quote=prop.evidence_quote,
                canonical_concept=prop.canonical_concept,
                shown_at_ms=current_ms if dec.action != EmitAction.QUEUE else 0,
            )

            superseded_uuid = (
                UUID(dec.target_card.suggestion_id)
                if dec.action == EmitAction.SUPERSEDE and dec.target_card is not None
                else None
            )
            if self._persistence is not None:
                resolved_uuid = await self._persistence.persist_matured_card(
                    session_id=sess_uuid,
                    card=tracked,
                    action=dec.action,
                    superseded_card_id=superseded_uuid,
                )
                tracked = TrackedCardState(
                    suggestion_id=str(resolved_uuid),
                    code_system=tracked.code_system,
                    code=tracked.code,
                    label=tracked.label,
                    confidence=tracked.confidence,
                    status=tracked.status,
                    evidence_segment_id=tracked.evidence_segment_id,
                    evidence_start=tracked.evidence_start,
                    evidence_end=tracked.evidence_end,
                    evidence_quote=tracked.evidence_quote,
                    canonical_concept=tracked.canonical_concept,
                    shown_at_ms=tracked.shown_at_ms,
                )

            CARDS_TOTAL.labels(action=dec.action.value).inc()
            dedup_id = f"card:{dec.action.value}:{prop.code}:{prop.evidence_segment_id}"
            payload: dict[str, Any] = {
                "type": f"card.{dec.action.value}",
                "suggestion_id": tracked.suggestion_id,
                "code_system": tracked.code_system,
                "code": tracked.code,
                "label": tracked.label,
                "confidence": tracked.confidence,
                "status": tracked.status,
                "evidence_segment_id": tracked.evidence_segment_id,
                "evidence_quote": tracked.evidence_quote,
                "superseded_code": dec.target_card.code if dec.target_card else None,
            }
            emitted.append((sess_uuid, item.fence_token, dedup_id, payload, tracked))

        return emitted

    async def reprocess_rewound_window(
        self,
        state: SessionStateSnapshot,
        *,
        fence_token: int,
    ) -> ProcessorOutput:
        """Re-run NER + ConText + PendingQuestions across all 12 turns after role flip."""
        session_uuid = UUID(state.session_id)
        dek: bytes | None = None
        if self._persistence is not None:
            dek, _ = await self._persistence.load_session_context(session_uuid)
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


__all__ = [
    "EntityPersistenceProtocol",
    "FastClinicalNlpProcessor",
    "SqlEntityPersistence",
    "TurnNlpOutput",
    "card_state_key",
    "run_phase4_turn_sync",
]

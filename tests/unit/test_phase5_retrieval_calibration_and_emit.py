"""Unit tests for Phase 5 linking, RRF, hierarchy pruning, calibration, and O(1) min-heap."""

from __future__ import annotations

import math

from anamnesis.config import EmitSettings
from anamnesis.domain.enums import CardStatus, CodeSystem, CtxStatus
from anamnesis.domain.ids import new_id
from anamnesis.nlp.calibration import (
    TemperatureScaledSigmoidCalibrator,
    fit_isotonic_pava,
    maybe_promote_isotonic_calibrator,
)
from anamnesis.nlp.context_rules import ResolvedEntity
from anamnesis.nlp.emit import (
    CandidateProposal,
    EmitAction,
    StabilityHoldHeap,
    TrackedCardState,
    card_state_key,
    decide_card_action,
    handle_contradiction_on_active_cards,
)
from anamnesis.nlp.hierarchy import prune_hierarchy_and_laterality
from anamnesis.nlp.link import (
    ConceptLinker,
    DeterministicClinicalBiEncoder,
    TwoTierEmbeddingCache,
)
from anamnesis.nlp.rerank import BatchedCrossEncoderReranker
from anamnesis.nlp.retrieve import RetrievedCandidate, reciprocal_rank_fusion
from anamnesis.streaming.executor import InferenceExecutor


class _FakeBinaryRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        self.store[key] = value
        return True


async def test_sapbert_biencoder_cosine_alignment_and_two_tier_lru_redis_cache() -> None:
    enc = DeterministicClinicalBiEncoder()
    v_spoken, v_right, v_left = enc.encode_batch(
        [
            "Pain in right knee aches going down stairs",
            "M25.561 Pain in right knee",
            "M25.562 Pain in left knee",
        ]
    )
    assert len(v_spoken) == 768
    assert math.isclose(sum(x * x for x in v_spoken), 1.0, rel_tol=1e-4)

    cos_right = sum(a * b for a, b in zip(v_spoken, v_right, strict=True))
    cos_left = sum(a * b for a, b in zip(v_spoken, v_left, strict=True))
    assert cos_right > cos_left  # Right knee complaint aligns closer to M25.561 than M25.562!

    fake_redis = _FakeBinaryRedis()
    cache_worker_1 = TwoTierEmbeddingCache(maxsize=4, redis=fake_redis)
    cache_worker_2 = TwoTierEmbeddingCache(maxsize=4, redis=fake_redis)

    # Miss on worker 1 -> populates L1 + Redis L2
    vec1 = await cache_worker_1.get_or_encode("right knee aches", enc)
    assert cache_worker_1.misses == 1
    # L1 hit on worker 1
    vec1_again = await cache_worker_1.get_or_encode("Right, knee! aches", enc)
    assert cache_worker_1.l1_hits == 1
    assert vec1 == vec1_again
    # L2 Redis hit on worker 2 (zero re-encoding!)
    vec2 = await cache_worker_2.get_or_encode("right knee aches", enc)
    assert cache_worker_2.l2_hits == 1
    assert cache_worker_2.misses == 0
    assert math.isclose(vec1[0], vec2[0], abs_tol=1e-5)


def test_weighted_rrf_and_hierarchy_laterality_pruner() -> None:
    fused = reciprocal_rank_fusion(
        {
            "map": ["M25.561", "M25.562"],
            "lexical": ["M25.569", "M25.561"],
            "dense": ["M25.561", "M25.569"],
        },
        k=60,
        weights={"map": 1.5, "lexical": 1.0, "dense": 1.0},
    )
    assert fused[0][0] == "M25.561"

    cands = [
        RetrievedCandidate(
            CodeSystem.ICD10CM, "M25.5", "Pain in joint", "M25", (), False, 3, 3, 0.5, 0.03
        ),
        RetrievedCandidate(
            CodeSystem.ICD10CM, "M25.561", "Pain in right knee", "M25", (), True, 1, 1, 0.85, 0.05
        ),
        RetrievedCandidate(
            CodeSystem.ICD10CM, "M25.562", "Pain in left knee", "M25", (), False, 2, 2, 0.65, 0.04
        ),
        RetrievedCandidate(
            CodeSystem.ICD10CM,
            "M25.569",
            "Pain in unspecified knee",
            "M25",
            (),
            False,
            4,
            4,
            0.60,
            0.03,
        ),
    ]

    # 1. Spoken "right" -> keeps ONLY M25.561 (prunes parent M25.5, left M25.562, unspec M25.569!)
    right_pruned = prune_hierarchy_and_laterality(cands, spoken_laterality="right")
    assert [c.code for c in right_pruned] == ["M25.561"]

    # 2. Spoken "unspecified" -> NEVER guesses right/left; keeps unspecified M25.569!
    unspec_pruned = prune_hierarchy_and_laterality(cands, spoken_laterality="unspecified")
    assert [c.code for c in unspec_pruned] == ["M25.569"]


async def test_reranker_and_two_stage_cold_to_warm_calibration_gate() -> None:
    executor = InferenceExecutor(max_workers=1)
    try:
        linker = ConceptLinker()
        ent = ResolvedEntity(
            segment_id=str(new_id()),
            char_start=0,
            char_end=24,
            span_text="aches going down stairs",
            label="SYMPTOM",
            canonical="pain",
            body_site="knee",
            laterality="right",
            ctx_status=CtxStatus.AFFIRMED,
            experiencer="patient",
            eligible=True,
        )
        linked = await linker.link_entity(
            ent, segment_text="My right knee aches going down stairs."
        )
        reranker = BatchedCrossEncoderReranker(executor)
        cands = [
            RetrievedCandidate(
                CodeSystem.ICD10CM,
                "M25.561",
                "Pain in right knee",
                "M25",
                ("right knee ache",),
                True,
                1,
                1,
                0.82,
                0.056,
            ),
            RetrievedCandidate(
                CodeSystem.ICD10CM,
                "M54.50",
                "Low back pain, unspecified",
                "M54",
                (),
                False,
                8,
                9,
                0.15,
                0.015,
            ),
        ]
        reranked = await reranker.rerank(linked, cands)
        cold = TemperatureScaledSigmoidCalibrator()
        calibrated = cold.calibrate_candidates(reranked)
        assert calibrated[0].candidate.code == "M25.561"
        assert calibrated[0].calibrated_prob >= 0.75
        assert calibrated[1].calibrated_prob < 0.40

        # Safeguard #8: < 300 decisions MUST stay on Stage-1 Sigmoid!
        small_data = [(-2.0, 0), (2.5, 1)] * 50  # 100 < 300
        blocked = maybe_promote_isotonic_calibrator(small_data, cold_calibrator=cold)
        assert blocked.promoted is False
        assert blocked.calibrator.stage == "cold_temperature_sigmoid"

        # >= 300 decisions from a miscalibrated shifted step distribution -> promotes PAVA Isotonic!
        shifted_samples: list[tuple[float, int]] = []
        for i in range(360):
            logit_x = -2.0 + (4.0 * (i % 60) / 60.0)
            # Sharp threshold around logit = -0.5 where default sigmoid (bias=0.35) under-predicts
            y = 1 if logit_x > -0.4 else 0
            shifted_samples.append((logit_x, y))

        promoted = maybe_promote_isotonic_calibrator(shifted_samples, cold_calibrator=cold)
        assert promoted.promoted is True
        assert promoted.calibrator.stage == "warm_isotonic_pava"
        assert promoted.warm_brier is not None and promoted.warm_brier < promoted.cold_brier

        # Verify PAVA monotonicity invariant across full range
        iso = fit_isotonic_pava(shifted_samples)
        prev_p = -1.0
        for step in range(-30, 31):
            cur_p = iso.predict_proba(step / 10.0)
            assert cur_p >= prev_p
            prev_p = cur_p
    finally:
        executor.shutdown(wait=True)


def test_non_blocking_min_heap_o1_cancellation_and_anti_fatigue_card_rules() -> None:
    cfg = EmitSettings(
        show_threshold=0.60,
        redisplay_after_decline=0.92,
        stability_hold_ms=800,
        max_cards_per_minute=2,
    )
    active: dict[str, dict[str, object]] = {}
    session_id = str(new_id())

    # 1. Propose M25.569 (unspecified knee, p=0.70) onto 800ms heap at t=1000ms
    p_unspec = CandidateProposal(
        session_id=session_id,
        code_system=CodeSystem.ICD10CM,
        code="M25.569",
        label="Pain in unspecified knee",
        calibrated_prob=0.70,
        evidence_segment_id=str(new_id()),
        evidence_start=0,
        evidence_end=10,
        evidence_quote="my knee hurts",
        canonical_concept="pain",
    )
    dec1 = decide_card_action(active, p_unspec, cfg, now_ms=1000)
    assert dec1.action == EmitAction.PROPOSE

    heap = StabilityHoldHeap(hold_ms=800)
    heap.push(dec1, now_ms=1000, fence_token=1)
    assert heap.pop_due(1500) == []  # Still inside 800ms stability hold!

    # Self-correction arrives at t=1600ms (200ms BEFORE card fires!) -> O(1) cancel!
    cancelled = heap.cancel_by_concept(session_id, "pain")
    assert len(cancelled) == 1
    assert heap.pop_due(2000) == []  # Wrong card NEVER fired!

    # 2. Matured M25.569 superseded by more specific M25.561 (p=0.88 > 0.70)
    active[card_state_key("icd10cm", "M25.569")] = TrackedCardState(
        suggestion_id=str(new_id()),
        code_system="icd10cm",
        code="M25.569",
        label="Pain in unspecified knee",
        confidence=0.70,
        status=CardStatus.PROPOSED.value,
        evidence_segment_id=str(new_id()),
        evidence_start=0,
        evidence_end=10,
        evidence_quote="knee hurts",
        canonical_concept="pain",
        shown_at_ms=2000,
    ).to_dict()

    p_right = CandidateProposal(
        session_id=session_id,
        code_system=CodeSystem.ICD10CM,
        code="M25.561",
        label="Pain in right knee",
        calibrated_prob=0.88,
        evidence_segment_id=str(new_id()),
        evidence_start=0,
        evidence_end=16,
        evidence_quote="right knee hurts",
        canonical_concept="pain",
        laterality="right",
    )
    dec_sup = decide_card_action(active, p_right, cfg, now_ms=2500)
    assert dec_sup.action == EmitAction.SUPERSEDE

    # 3. Sticky ACCEPTED card: late contradiction sets `check_this=True`, never deletes!
    active_accepted = {
        card_state_key("icd10cm", "M25.561"): TrackedCardState(
            suggestion_id=str(new_id()),
            code_system="icd10cm",
            code="M25.561",
            label="Pain in right knee",
            confidence=0.88,
            status=CardStatus.ACCEPTED.value,
            evidence_segment_id=str(new_id()),
            evidence_start=0,
            evidence_end=16,
            evidence_quote="right knee hurts",
            canonical_concept="pain",
            shown_at_ms=3000,
        ).to_dict()
    }
    outcomes = handle_contradiction_on_active_cards(active_accepted, canonical_concept="pain")
    assert len(outcomes) == 1
    assert outcomes[0][0] == EmitAction.FLAG_REVIEW
    assert outcomes[0][1].status == CardStatus.ACCEPTED.value
    assert outcomes[0][1].check_this is True

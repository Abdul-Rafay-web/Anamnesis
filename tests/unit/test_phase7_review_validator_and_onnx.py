"""Phase 7 unit tests: 4-Wall Hallucination Cage, INT8 ONNX promotion, and CMS tie swap."""

from __future__ import annotations

from pathlib import Path

from scripts.export_onnx import (
    evaluate_promotion_gate,
    export_and_verify_int8_model,
    quantize_fp32_matrix_to_int8,
)

from anamnesis.billing.ncci import compute_claim_capsule_hash, verify_claim_capsule
from anamnesis.billing.rules import (
    ServiceSliceInput,
    allocate_cms_units,
    compute_billing_allocation,
)
from anamnesis.domain.enums import CodeSystem, CtxStatus, MinutePolicy, TimedRule
from anamnesis.domain.ids import new_id
from anamnesis.review.llm_review import run_weekly_calibration_promotion_job
from anamnesis.review.validator import (
    AllowedCandidateCode,
    RawLlmReviewItem,
    RedactedSegmentView,
    SpanPolarityView,
    find_verbatim_quote_span,
    validate_llm_review_findings,
)


def test_four_wall_hallucination_cage_blocks_every_hallucination_class() -> None:
    seg1_id = new_id()
    seg2_id = new_id()
    bogus_seg_id = new_id()

    segments = {
        seg1_id: RedactedSegmentView(
            segment_id=seg1_id,
            seq=1,
            speaker_role="patient",
            start_ms=10_000,
            end_ms=18_000,
            text_redacted="No numbness or tingling, bas my right knee aches going down stairs.",
        ),
        seg2_id: RedactedSegmentView(
            segment_id=seg2_id,
            seq=2,
            speaker_role="patient",
            start_ms=20_000,
            end_ms=26_000,
            text_redacted="My lower back stiffness flares up after standing.",
        ),
    }

    allowed = {
        (CodeSystem.ICD10CM, "M25.561"): AllowedCandidateCode(
            code_system=CodeSystem.ICD10CM,
            code="M25.561",
            label="Pain in right knee",
            max_calibrated_prob=0.91,
        ),
        (CodeSystem.ICD10CM, "M54.50"): AllowedCandidateCode(
            code_system=CodeSystem.ICD10CM,
            code="M54.50",
            label="Low back pain, unspecified",
            max_calibrated_prob=0.79,
        ),
        (CodeSystem.ICD10CM, "R20.2"): AllowedCandidateCode(
            code_system=CodeSystem.ICD10CM,
            code="R20.2",
            label="Paresthesia of skin",
            max_calibrated_prob=0.65,
        ),
    }

    # Clinician already accepted M25.561
    already_decided = {(CodeSystem.ICD10CM, "M25.561")}

    # "numbness or tingling" in seg1 is NEGATED (chars 3..23)
    polarity_spans = (
        SpanPolarityView(
            segment_id=seg1_id,
            char_start=3,
            char_end=23,
            ctx_status=CtxStatus.NEGATED,
            eligible=False,
        ),
    )

    raw_items = [
        # 1. Wall 1A: Already decided by clinician -> rejected
        RawLlmReviewItem(
            code_system=CodeSystem.ICD10CM,
            code="M25.561",
            evidence_segment_id=seg1_id,
            evidence_quote="right knee aches going down stairs",
        ),
        # 2. Wall 1B: Invented code outside session candidates -> rejected
        RawLlmReviewItem(
            code_system=CodeSystem.ICD10CM,
            code="G99.999",
            evidence_segment_id=seg1_id,
            evidence_quote="right knee aches",
        ),
        # 3. Wall 2: Non-existent segment ID -> rejected
        RawLlmReviewItem(
            code_system=CodeSystem.ICD10CM,
            code="M54.50",
            evidence_segment_id=bogus_seg_id,
            evidence_quote="lower back stiffness",
        ),
        # 4. Wall 3A: Paraphrased / fabricated quote not in segment -> rejected
        RawLlmReviewItem(
            code_system=CodeSystem.ICD10CM,
            code="M54.50",
            evidence_segment_id=seg2_id,
            evidence_quote="severe lumbar disc herniation pain",
        ),
        # 5. Wall 3B: Quote splicing with ellipsis "..." -> rejected
        RawLlmReviewItem(
            code_system=CodeSystem.ICD10CM,
            code="M54.50",
            evidence_segment_id=seg2_id,
            evidence_quote="My lower back ... after standing",
        ),
        # 6. Wall 4: Quote from a NEGATED span ("numbness or tingling") -> rejected
        RawLlmReviewItem(
            code_system=CodeSystem.ICD10CM,
            code="R20.2",
            evidence_segment_id=seg1_id,
            evidence_quote="numbness or tingling",
        ),
        # 7. VALID proposal with extra whitespace/case difference -> accepted with exact offsets!
        RawLlmReviewItem(
            code_system=CodeSystem.ICD10CM,
            code="M54.50",
            evidence_segment_id=seg2_id,
            evidence_quote="  LOWER   back stiffness flares up ",
            confidence=0.82,
            rationale="Verbatim low back stiffness complaint",
        ),
    ]

    report = validate_llm_review_findings(
        raw_items,
        allowed_candidates=allowed,
        already_decided_codes=already_decided,
        segments_by_id=segments,
        polarity_spans=polarity_spans,
    )

    assert len(report.accepted) == 1
    good = report.accepted[0]
    assert good.code == "M54.50"
    assert good.evidence_quote == "lower back stiffness flares up"
    assert (
        segments[seg2_id].text_redacted[good.evidence_start : good.evidence_end]
        == "lower back stiffness flares up"
    )

    reasons = [r.reason for r in report.rejected]
    assert reasons == [
        "code_already_decided_by_clinician",
        "code_not_in_session_candidates",
        "segment_not_in_session",
        "quote_not_verbatim_in_segment",
        "quote_not_verbatim_in_segment",
        "span_negated_or_ineligible",
    ]


def test_find_verbatim_quote_span_recovers_exact_offsets_under_whitespace_folding() -> None:
    text = "Patient   reports   right   knee   aches   going down stairs."
    match = find_verbatim_quote_span(text, "right knee aches going down")
    assert match is not None
    start, end, exact = match
    assert text[start:end] == exact
    assert exact == "right   knee   aches   going down"


def test_int8_dynamic_quantization_and_promotion_gate(tmp_path: Path) -> None:
    matrix = [[0.4 * ((r + 1) / 32.0) * ((-1) ** c) for c in range(64)] for r in range(32)]
    bundle = quantize_fp32_matrix_to_int8("test.linear", matrix)

    assert bundle.fp32_byte_size == 32 * 64 * 4
    assert bundle.int8_byte_size == (32 * 64) + (32 * 4)
    assert (bundle.fp32_byte_size / bundle.int8_byte_size) > 3.7
    assert bundle.max_reconstruction_error < 0.005

    # Promotion gate rejects F1 regression or p95 > 250ms
    ok_f1, reason_f1 = evaluate_promotion_gate(
        baseline_macro_f1=0.95,
        candidate_macro_f1=0.91,
        p95_latency_ms=40.0,
        compression_ratio=3.8,
    )
    assert not ok_f1
    assert "rejected_f1_regression" in reason_f1

    ok_lat, reason_lat = evaluate_promotion_gate(
        baseline_macro_f1=0.92,
        candidate_macro_f1=0.95,
        p95_latency_ms=285.0,
        compression_ratio=3.8,
    )
    assert not ok_lat
    assert "rejected_p95_latency" in reason_lat

    # Full export + challenge set benchmark passes promotion gate
    report = export_and_verify_int8_model(tmp_path, baseline_macro_f1=0.92)
    assert report.promoted is True
    assert report.compression_ratio >= 3.7
    assert report.p95_latency_ms <= 250.0
    assert report.candidate_macro_f1 >= 0.92
    assert Path(report.artifact_path).exists()


async def test_weekly_calibration_promotion_job_requires_300_samples() -> None:
    small_samples = [(-1.5, 0), (1.8, 1)] * 50  # 100 < 300
    res = await run_weekly_calibration_promotion_job(small_samples)
    assert res["promoted"] is False
    assert res["stage"] == "cold_temperature_sigmoid"


def test_cms_tie_breaker_preference_swap_and_capsule_verification() -> None:
    # 10m (97110) + 10m (97140) + 10m (97530) = 30m -> 2 CMS units
    mins = {"97110": 10, "97140": 10, "97530": 10}
    default_units, ties = allocate_cms_units(mins)
    assert default_units == {"97110": 1, "97140": 1}
    assert ties == ("97110", "97140", "97530")

    # Clinician swaps tie priority to favor 97530 and 97140
    swapped_units, _ = allocate_cms_units(
        mins,
        preferred_tie_codes=("97530", "97140", "97110"),
    )
    assert swapped_units == {"97140": 1, "97530": 1}

    # Verify Claim Time-Capsule preserves and validates preferred_tie_codes
    slices = [
        ServiceSliceInput("97110", True, 0, 600_000),
        ServiceSliceInput("97140", True, 600_000, 1_200_000),
        ServiceSliceInput("97530", True, 1_200_000, 1_800_000),
    ]
    alloc = compute_billing_allocation(
        slices,
        timed_rule=TimedRule.CMS_8_MINUTE,
        minute_policy=MinutePolicy.FLOOR_WHOLE_MINUTES,
        preferred_tie_codes=("97530", "97140"),
    )
    capsule = {
        "session_id": str(new_id()),
        "claim_version": 1,
        "engine_version": alloc.engine_version,
        "discipline": "pt",
        "timed_rule": "cms_8_minute",
        "minute_policy": "floor_whole_minutes",
        "preferred_tie_codes": ["97530", "97140"],
        "diagnoses": [{"pointer": 1, "icd_code": "M25.561"}],
        "services": [
            {
                "id": "s1",
                "cpt_code": "97110",
                "is_timed": True,
                "start_ms": 0,
                "end_ms": 600_000,
            },
            {
                "id": "s2",
                "cpt_code": "97140",
                "is_timed": True,
                "start_ms": 600_000,
                "end_ms": 1_200_000,
            },
            {
                "id": "s3",
                "cpt_code": "97530",
                "is_timed": True,
                "start_ms": 1_200_000,
                "end_ms": 1_800_000,
            },
        ],
        "pauses": [],
        "lines": [
            {
                "cpt_code": ln.cpt_code,
                "is_timed": ln.is_timed,
                "minutes": ln.minutes,
                "units": ln.units,
                "modifiers": ["GP"],
                "pointers": [1],
            }
            for ln in alloc.lines
        ],
    }
    capsule["claim_hash"] = compute_claim_capsule_hash(capsule)
    ver = verify_claim_capsule(capsule)
    assert ver.valid is True
    assert ver.recomputed_units_match is True

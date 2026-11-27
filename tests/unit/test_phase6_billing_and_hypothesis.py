"""Phase 6 unit tests + YAML golden table + 10,000 Hypothesis property-based fuzz runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from anamnesis.billing.ncci import (
    build_diagnosis_pointers,
    check_ncci_conflicts,
    compute_claim_capsule_hash,
    modifiers_for_discipline,
    verify_claim_capsule,
)
from anamnesis.billing.rules import (
    MsInterval,
    ServiceSliceInput,
    allocate_ama_units,
    allocate_cms_units,
    compute_active_ms,
    compute_billing_allocation,
    subtract_pauses,
    units_for_minutes,
)
from anamnesis.cli import main as cli_main
from anamnesis.domain.enums import Discipline, MinutePolicy, SpeakerRole, TimedRule
from anamnesis.nlp.services import (
    check_five_minute_silence,
    detect_clinician_service_boundary,
)

_BILLING_YAML_PATH = Path(__file__).resolve().parent.parent.parent / "eval" / "billing_cases.yaml"


def test_yaml_golden_billing_table_cms_vs_ama() -> None:
    doc = yaml.safe_load(_BILLING_YAML_PATH.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = doc["cases"]
    assert len(cases) >= 7

    for case in cases:
        policy = MinutePolicy(str(case["minute_policy"]))
        svcs = [
            ServiceSliceInput(
                cpt_code=str(s["cpt_code"]),
                is_timed=bool(s["is_timed"]),
                start_ms=int(s["start_ms"]),
                end_ms=int(s["end_ms"]),
            )
            for s in case["services"]
        ]
        pauses = [MsInterval(int(p["start_ms"]), int(p["end_ms"])) for p in case.get("pauses", [])]

        cms_res = compute_billing_allocation(
            svcs, pauses=pauses, timed_rule=TimedRule.CMS_8_MINUTE, minute_policy=policy
        )
        ama_res = compute_billing_allocation(
            svcs, pauses=pauses, timed_rule=TimedRule.AMA_MIDPOINT, minute_policy=policy
        )

        cms_map = {ln.cpt_code: ln.units for ln in cms_res.lines}
        ama_map = {ln.cpt_code: ln.units for ln in ama_res.lines}
        assert cms_map == case["expected_cms"], f"CMS mismatch on {case['id']}"
        assert ama_map == case["expected_ama"], f"AMA mismatch on {case['id']}"


def test_clinician_gated_service_detector_and_five_minute_silence_prompt() -> None:
    # Safeguard #1: Patient saying "quad sets" NEVER proposes a timer!
    pat_props = detect_clinician_service_boundary(
        speaker_role=SpeakerRole.PATIENT,
        discipline=Discipline.PT,
        segment_id="seg-1",
        segment_start_ms=5_000,
        text="I did quad sets and straight leg raises yesterday.",
    )
    assert pat_props == []

    # Clinician instruction proposes backdated `97110` start at `segment_start_ms`!
    clin_props = detect_clinician_service_boundary(
        speaker_role=SpeakerRole.CLINICIAN,
        discipline=Discipline.PT,
        segment_id="seg-2",
        segment_start_ms=12_340,
        text="Okay, let's start with quad sets and straight leg raises.",
    )
    assert len(clin_props) == 1
    assert clin_props[0].kind == "propose_start"
    assert clin_props[0].cpt_code == "97110"
    assert clin_props[0].timestamp_ms == 12_340

    # Transition phrase proposes closing running timer
    stop_props = detect_clinician_service_boundary(
        speaker_role=SpeakerRole.CLINICIAN,
        discipline=Discipline.PT,
        segment_id="seg-3",
        segment_start_ms=912_340,
        text="Okay, we're done with that exercise.",
        running_cpt_code="97110",
    )
    assert len(stop_props) == 1 and stop_props[0].kind == "propose_stop"

    # 5-minute silence gentle check
    assert (
        check_five_minute_silence(
            running_service_id="s1",
            running_cpt_code="97140",
            last_clinician_speech_ms=10_000,
            now_ms=250_000,
        )
        is None
    )
    prompt = check_five_minute_silence(
        running_service_id="s1",
        running_cpt_code="97140",
        last_clinician_speech_ms=10_000,
        now_ms=315_000,
    )
    assert prompt is not None and "97140" in prompt.prompt_text


def test_modifiers_diagnosis_pointers_ncci_and_cli_verify_claim(tmp_path: Path) -> None:
    assert modifiers_for_discipline(Discipline.PT) == ["GP"]
    assert modifiers_for_discipline(Discipline.OT) == ["GO"]
    assert modifiers_for_discipline(Discipline.SLP) == ["GN"]
    assert modifiers_for_discipline(Discipline.PHYSICIAN) == []

    # Primary diagnosis ALWAYS gets pointer 1 even if secondary has higher confidence!
    ptrs = build_diagnosis_pointers(
        [("M54.50", False, 0.96), ("M25.561", True, 0.81), ("R26.89", False, 0.77)]
    )
    assert ptrs == [(1, "M25.561"), (2, "M54.50"), (3, "R26.89")]

    warnings = check_ncci_conflicts(["97140", "97530", "97161", "97162"])
    severities = {(w.column1_code, w.column2_code): w.severity for w in warnings}
    assert severities[("97161", "97162")] == "block_pair"
    assert severities[("97140", "97530")] == "modifier_required"

    capsule: dict[str, Any] = {
        "session_id": "01936b00-0000-7000-8000-000000000001",
        "claim_version": 1,
        "engine_version": "2.0.0",
        "discipline": "pt",
        "timed_rule": "cms_8_minute",
        "minute_policy": "floor_whole_minutes",
        "diagnoses": [{"pointer": 1, "icd_code": "M25.561"}],
        "services": [{"cpt_code": "97110", "is_timed": True, "start_ms": 0, "end_ms": 960_000}],
        "pauses": [{"start_ms": 60_000, "end_ms": 120_000}],
        "lines": [{"cpt_code": "97110", "is_timed": True, "minutes": 15, "units": 1}],
    }
    capsule["claim_hash"] = compute_claim_capsule_hash(capsule)
    cap_file = tmp_path / "claim_capsule.json"
    import json

    cap_file.write_text(json.dumps(capsule), encoding="utf-8")
    assert cli_main(["verify-claim", str(cap_file)]) == 0

    # Tamper 1 unit -> CLI returns non-zero exit code 1!
    capsule["lines"][0]["units"] = 2
    cap_file.write_text(json.dumps(capsule), encoding="utf-8")
    assert cli_main(["verify-claim", str(cap_file)]) == 1


# =============================================================================
# 10,000 Hypothesis Property-Based Mathematical Proof Runs (4 x 2,500 examples)
# =============================================================================

_interval_pair_st = st.tuples(
    st.integers(min_value=0, max_value=3_600_000),
    st.integers(min_value=0, max_value=3_600_000),
).map(lambda ab: MsInterval(min(ab[0], ab[1]), max(ab[0], ab[1])))


@settings(max_examples=2_500, deadline=None)
@given(
    service=_interval_pair_st,
    pauses=st.lists(_interval_pair_st, max_size=8),
    extra_pause=_interval_pair_st,
)
def test_property_1_pause_set_subtraction_invariants(
    service: MsInterval,
    pauses: list[MsInterval],
    extra_pause: MsInterval,
) -> None:
    pieces = subtract_pauses(service, pauses)
    active = sum(p.duration_ms for p in pieces)

    # 1. Boundedness: active_ms in [0, service.duration_ms]
    assert 0 <= active <= service.duration_ms

    # 2. Disjoint, sorted, strictly inside [service.start_ms, service.end_ms)
    for idx, piece in enumerate(pieces):
        assert service.start_ms <= piece.start_ms < piece.end_ms <= service.end_ms
        if idx > 0:
            assert pieces[idx - 1].end_ms <= piece.start_ms

    # 3. Order & idempotence invariance: reversed or duplicated pauses give identical active_ms
    assert compute_active_ms(service.start_ms, service.end_ms, list(reversed(pauses))) == active
    assert compute_active_ms(service.start_ms, service.end_ms, [*pauses, *pauses]) == active

    # 4. Monotonicity: adding another pause can NEVER increase active_ms
    with_extra = compute_active_ms(service.start_ms, service.end_ms, [*pauses, extra_pause])
    assert with_extra <= active


@settings(max_examples=2_500, deadline=None)
@given(
    mins_map=st.dictionaries(
        keys=st.sampled_from(["97110", "97112", "97116", "97140", "97530", "97535"]),
        values=st.integers(min_value=0, max_value=120),
        max_size=6,
    )
)
def test_property_2_cms_8_minute_conservation_and_bounds(
    mins_map: dict[str, int],
) -> None:
    units_map, _ties = allocate_cms_units(mins_map)
    total_mins = sum(m for m in mins_map.values() if m > 0)
    expected_total_units = units_for_minutes(total_mins)

    assert sum(units_map.values()) == expected_total_units
    if total_mins < 8:
        assert units_map == {}

    for code, u in units_map.items():
        m = mins_map[code]
        assert (m // 15) <= u <= (m // 15) + 1


@settings(max_examples=2_500, deadline=None)
@given(
    mins_map=st.dictionaries(
        keys=st.sampled_from(["97110", "97112", "97140", "97530"]),
        values=st.integers(min_value=0, max_value=120),
        min_size=1,
        max_size=4,
    ),
    extra_mins=st.integers(min_value=0, max_value=120),
)
def test_property_3_ama_midpoint_code_independence(
    mins_map: dict[str, int],
    extra_mins: int,
) -> None:
    ama_base = allocate_ama_units(mins_map)
    ama_with_other = allocate_ama_units({**mins_map, "97750": extra_mins})

    for code in mins_map:
        assert ama_base.get(code, 0) == ama_with_other.get(code, 0)
        assert ama_base.get(code, 0) == units_for_minutes(mins_map[code])


@settings(max_examples=2_500, deadline=None)
@given(
    dur_ms=st.integers(min_value=480_000, max_value=3_600_000),
    pause_ms=st.integers(min_value=0, max_value=240_000),
)
def test_property_4_claim_capsule_hash_reproducibility_and_tamper_detection(
    dur_ms: int,
    pause_ms: int,
) -> None:
    svcs = [ServiceSliceInput("97110", True, 0, dur_ms)]
    pauses = [MsInterval(0, pause_ms)] if pause_ms > 0 else []
    alloc = compute_billing_allocation(svcs, pauses=pauses)

    capsule: dict[str, Any] = {
        "session_id": "01936b00-0000-7000-8000-000000000099",
        "claim_version": 1,
        "engine_version": alloc.engine_version,
        "discipline": "pt",
        "timed_rule": "cms_8_minute",
        "minute_policy": "floor_whole_minutes",
        "diagnoses": [],
        "services": [{"cpt_code": "97110", "is_timed": True, "start_ms": 0, "end_ms": dur_ms}],
        "pauses": [{"start_ms": 0, "end_ms": pause_ms}] if pause_ms > 0 else [],
        "lines": [
            {"cpt_code": ln.cpt_code, "is_timed": True, "minutes": ln.minutes, "units": ln.units}
            for ln in alloc.lines
        ],
    }
    capsule["claim_hash"] = compute_claim_capsule_hash(capsule)
    assert verify_claim_capsule(capsule).valid is True

    # Mutating end_ms by +1 ms without updating hash MUST fail verification!
    tampered = dict(capsule)
    tampered["services"] = [
        {"cpt_code": "97110", "is_timed": True, "start_ms": 0, "end_ms": dur_ms + 1}
    ]
    assert verify_claim_capsule(tampered).valid is False

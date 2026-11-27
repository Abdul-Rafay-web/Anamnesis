"""Therapy discipline modifiers, diagnosis pointers, CMS NCCI edits & Claim Time-Capsule hash."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal

from anamnesis.billing.rules import (
    BILLING_ENGINE_VERSION,
    MsInterval,
    ServiceSliceInput,
    compute_billing_allocation,
)
from anamnesis.domain.enums import Discipline, MinutePolicy, TimedRule

DISCIPLINE_MODIFIERS: dict[Discipline, str | None] = {
    Discipline.PT: "GP",
    Discipline.OT: "GO",
    Discipline.SLP: "GN",
    Discipline.PHYSICIAN: None,
}


@dataclass(frozen=True, slots=True)
class NcciConflictWarning:
    """CMS National Correct Coding Initiative (NCCI) Procedure-to-Procedure warning."""

    column1_code: str
    column2_code: str
    modifier_indicator: Literal[0, 1]  # 0 = mutually exclusive, 1 = distinct modifier allowed
    severity: Literal["block_pair", "modifier_required"]
    explanation: str


# Curated outpatient PT/OT/SLP CMS NCCI Procedure-to-Procedure (PTP) edit pairs
# Format: `(col1, col2, indicator, explanation)`
OUTPATIENT_NCCI_PTP_EDITS: tuple[tuple[str, str, Literal[0, 1], str], ...] = (
    # Mutually exclusive PT evaluations & re-evaluation (Indicator 0)
    ("97161", "97162", 0, "Cannot bill two PT initial evaluation codes in the same visit."),
    ("97161", "97163", 0, "Cannot bill two PT initial evaluation codes in the same visit."),
    ("97162", "97163", 0, "Cannot bill two PT initial evaluation codes in the same visit."),
    ("97161", "97164", 0, "PT initial evaluation and PT re-evaluation are mutually exclusive."),
    ("97162", "97164", 0, "PT initial evaluation and PT re-evaluation are mutually exclusive."),
    ("97163", "97164", 0, "PT initial evaluation and PT re-evaluation are mutually exclusive."),
    # Mutually exclusive OT evaluations & re-evaluation (Indicator 0)
    ("97165", "97166", 0, "Cannot bill two OT initial evaluation codes in the same visit."),
    ("97165", "97167", 0, "Cannot bill two OT initial evaluation codes in the same visit."),
    ("97166", "97167", 0, "Cannot bill two OT initial evaluation codes in the same visit."),
    ("97165", "97168", 0, "OT initial evaluation and OT re-evaluation are mutually exclusive."),
    ("97166", "97168", 0, "OT initial evaluation and OT re-evaluation are mutually exclusive."),
    ("97167", "97168", 0, "OT initial evaluation and OT re-evaluation are mutually exclusive."),
    # Unattended vs Attended electrical stimulation (Indicator 0)
    ("97014", "97032", 0, "Unattended (97014) and attended (97032) e-stim conflict in NCCI."),
    # Distinct-procedure documentation pairs (Indicator 1 -> Modifier 59/XE if distinct)
    (
        "97140",
        "97530",
        1,
        (
            "Manual therapy (97140) with therapeutic activities (97530) requires "
            "distinct-interval documentation / modifier 59 or XE."
        ),
    ),
    (
        "97150",
        "97110",
        1,
        (
            "Group therapy (97150) with individual therex (97110) requires "
            "separate time intervals and modifier 59/XE."
        ),
    ),
    (
        "97750",
        "97161",
        1,
        "Physical performance test (97750) bundled into PT evaluation (97161) unless distinct.",
    ),
    (
        "97750",
        "97162",
        1,
        "Physical performance test (97750) bundled into PT evaluation (97162) unless distinct.",
    ),
    (
        "97750",
        "97163",
        1,
        "Physical performance test (97750) bundled into PT evaluation (97163) unless distinct.",
    ),
)


def modifiers_for_discipline(discipline: Discipline) -> list[str]:
    """Return CMS therapy plan-of-care modifier (`['GP']`, `['GO']`, `['GN']`, or `[]`)."""
    mod = DISCIPLINE_MODIFIERS.get(discipline)
    return [mod] if mod is not None else []


def build_diagnosis_pointers(
    accepted_diagnoses: list[tuple[str, bool, float]],
    *,
    max_pointers: int = 4,
) -> list[tuple[int, str]]:
    """Order accepted `(icd_code, is_primary, confidence)` into CMS 1..4 pointers (primary #1)."""
    dedup: dict[str, tuple[bool, float]] = {}
    for icd_code, is_primary, conf in accepted_diagnoses:
        prev = dedup.get(icd_code)
        if prev is None or (is_primary and not prev[0]) or conf > prev[1]:
            dedup[icd_code] = (is_primary, conf)

    ordered = sorted(
        dedup.items(),
        key=lambda kv: (0 if kv[1][0] else 1, -kv[1][1], kv[0]),
    )[:max_pointers]
    return [(idx, code) for idx, (code, _) in enumerate(ordered, start=1)]


def check_ncci_conflicts(cpt_codes: list[str] | set[str]) -> list[NcciConflictWarning]:
    """Check a session's active CPT codes against CMS NCCI PTP edit pairs (never auto-fixes)."""
    code_set = set(cpt_codes)
    warnings: list[NcciConflictWarning] = []
    for c1, c2, ind, reason in OUTPATIENT_NCCI_PTP_EDITS:
        if c1 in code_set and c2 in code_set:
            warnings.append(
                NcciConflictWarning(
                    column1_code=c1,
                    column2_code=c2,
                    modifier_indicator=ind,
                    severity="block_pair" if ind == 0 else "modifier_required",
                    explanation=reason,
                )
            )
    return warnings


def canonical_claim_capsule_payload(capsule: dict[str, Any]) -> bytes:
    """Serialize all deterministic claim inputs + outputs excluding `claim_hash` itself."""
    core: dict[str, Any] = {
        "session_id": str(capsule["session_id"]),
        "claim_version": int(capsule["claim_version"]),
        "engine_version": str(capsule.get("engine_version", BILLING_ENGINE_VERSION)),
        "discipline": str(capsule["discipline"]),
        "timed_rule": str(capsule["timed_rule"]),
        "minute_policy": str(capsule["minute_policy"]),
        "diagnoses": list(capsule["diagnoses"]),
        "services": list(capsule["services"]),
        "pauses": list(capsule["pauses"]),
        "lines": list(capsule["lines"]),
    }
    if capsule.get("preferred_tie_codes"):
        core["preferred_tie_codes"] = [str(c) for c in capsule["preferred_tie_codes"]]
    return json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_claim_capsule_hash(capsule: dict[str, Any]) -> str:
    """Compute tamper-evident SHA-256 hex digest of a canonical Claim Time-Capsule."""
    return hashlib.sha256(canonical_claim_capsule_payload(capsule)).hexdigest()


@dataclass(frozen=True, slots=True)
class ClaimVerificationResult:
    """Offline verification report produced by `verify_claim_capsule` / CLI."""

    valid: bool
    expected_hash: str
    computed_hash: str
    recomputed_units_match: bool
    reason: str


def verify_claim_capsule(capsule: dict[str, Any]) -> ClaimVerificationResult:
    """Verify both SHA-256 cryptographic integrity AND deterministic unit math offline."""
    expected_hash = str(capsule.get("claim_hash", ""))
    computed_hash = compute_claim_capsule_hash(capsule)
    if expected_hash != computed_hash:
        return ClaimVerificationResult(
            valid=False,
            expected_hash=expected_hash,
            computed_hash=computed_hash,
            recomputed_units_match=False,
            reason="sha256_hash_mismatch_capsule_tampered",
        )

    # Re-execute pure interval subtraction + CMS/AMA unit math from raw capsule inputs!
    services = [
        ServiceSliceInput(
            cpt_code=str(s["cpt_code"]),
            is_timed=bool(s["is_timed"]),
            start_ms=int(s["start_ms"]),
            end_ms=int(s["end_ms"]),
        )
        for s in capsule.get("services", [])
    ]
    pauses = [
        MsInterval(start_ms=int(p["start_ms"]), end_ms=int(p["end_ms"]))
        for p in capsule.get("pauses", [])
    ]
    recomputed = compute_billing_allocation(
        services,
        pauses=pauses,
        timed_rule=TimedRule(str(capsule["timed_rule"])),
        minute_policy=MinutePolicy(str(capsule["minute_policy"])),
        preferred_tie_codes=[str(c) for c in capsule.get("preferred_tie_codes", [])],
    )
    recomputed_pairs = [(ln.cpt_code, ln.units, ln.minutes) for ln in recomputed.lines]
    recorded_pairs = [
        (str(ln["cpt_code"]), int(ln["units"]), int(ln["minutes"]))
        for ln in capsule.get("lines", [])
    ]
    if recomputed_pairs != recorded_pairs:
        return ClaimVerificationResult(
            valid=False,
            expected_hash=expected_hash,
            computed_hash=computed_hash,
            recomputed_units_match=False,
            reason="deterministic_billing_math_mismatch",
        )

    return ClaimVerificationResult(
        valid=True,
        expected_hash=expected_hash,
        computed_hash=computed_hash,
        recomputed_units_match=True,
        reason="verified_authentic_and_reproducible",
    )

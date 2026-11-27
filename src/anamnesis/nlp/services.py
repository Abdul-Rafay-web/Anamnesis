"""Clinician-turn-gated therapy service boundary & 5-minute silence detector.

Implements LLD v2.0 Section 4.10 & Section 8 + Safeguard #1:
  1. Strict Clinician Gate: Patient turns NEVER propose therapy service timers
     (e.g., `"I did quad sets at home"` must never start a clinic `97110` timer!).
  2. Backdated Evidence Timestamp: Proposed service starts carry `segment.start_ms`
     so a clinician confirming 2 minutes later loses zero billable seconds.
  3. Evaluation Complexity Never Inferred: Codes `97161`, `97162`, `97163`, `97165`-`97167`
     are strictly chosen by the clinician, never auto-guessed from speech.
  4. 5-Minute Silence Gentle Check (`300,000 ms`): Emits a non-destructive `"still_active?"`
     nudge without ever auto-stopping a running timer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from anamnesis.domain.enums import Discipline, SpeakerRole

SILENCE_GENTLE_CHECK_MS = 5 * 60 * 1_000  # 300,000 ms (5 minutes)

# Canonical service concept -> (CPT code, short clean label, is_timed, allowed_disciplines)
SERVICE_CONCEPT_TO_CPT: dict[str, tuple[str, str, bool, frozenset[Discipline]]] = {
    "therapeutic_exercise": (
        "97110",
        "Therapeutic exercise, 15 min",
        True,
        frozenset({Discipline.PT, Discipline.OT}),
    ),
    "neuromuscular_reeducation": (
        "97112",
        "Neuromuscular re-education, 15 min",
        True,
        frozenset({Discipline.PT, Discipline.OT}),
    ),
    "gait_training": (
        "97116",
        "Gait training therapy, 15 min",
        True,
        frozenset({Discipline.PT}),
    ),
    "manual_therapy": (
        "97140",
        "Manual therapy techniques, 15 min",
        True,
        frozenset({Discipline.PT, Discipline.OT}),
    ),
    "functional_activities": (
        "97530",
        "Functional therapeutic activities, 15 min",
        True,
        frozenset({Discipline.PT, Discipline.OT}),
    ),
    "self_care_training": (
        "97535",
        "Self-care and home management training, 15 min",
        True,
        frozenset({Discipline.OT, Discipline.PT}),
    ),
    "speech_therapy": (
        "92507",
        "Individual speech and language therapy",
        False,
        frozenset({Discipline.SLP}),
    ),
    "swallowing_therapy": (
        "92526",
        "Swallowing and oral function therapy",
        False,
        frozenset({Discipline.SLP}),
    ),
}

_SERVICE_SPEECH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\b(?:quad\s+sets?|straight\s+leg\s+raises?|clamshells?|heel\s+slides?|"
            r"hamstring\s+stretches|therapeutic\s+exercises?|therex|rom\s+exercises?|"
            r"strengthening\s+exercises?)\b",
            re.IGNORECASE,
        ),
        "therapeutic_exercise",
    ),
    (
        re.compile(
            r"\b(?:neuromuscular\s+re-?education|balance\s+training|balance\s+board|"
            r"single\s+leg\s+stance|proprioception)\b",
            re.IGNORECASE,
        ),
        "neuromuscular_reeducation",
    ),
    (
        re.compile(
            r"\b(?:gait\s+training|stair\s+training|practice\s+walking\s+with|"
            r"ambulation\s+training|walker\s+training)\b",
            re.IGNORECASE,
        ),
        "gait_training",
    ),
    (
        re.compile(
            r"\b(?:manual\s+therapy|joint\s+mobilization|soft\s+tissue\s+(?:work|release)|"
            r"myofascial\s+release)\b",
            re.IGNORECASE,
        ),
        "manual_therapy",
    ),
    (
        re.compile(
            r"\b(?:sit\s+to\s+stand\s+drills?|functional\s+activities|"
            r"therapeutic\s+activities|lifting\s+mechanics)\b",
            re.IGNORECASE,
        ),
        "functional_activities",
    ),
    (
        re.compile(
            r"\b(?:adl\s+training|self-?care\s+training|dressing\s+practice|"
            r"home\s+management\s+training)\b",
            re.IGNORECASE,
        ),
        "self_care_training",
    ),
    (
        re.compile(
            r"\b(?:articulation\s+drills?|speech\s+therapy\s+exercises?)\b",
            re.IGNORECASE,
        ),
        "speech_therapy",
    ),
    (
        re.compile(
            r"\b(?:swallowing\s+exercises?|effortful\s+swallow|mendelsohn)\b",
            re.IGNORECASE,
        ),
        "swallowing_therapy",
    ),
)

_START_CUE_RE = re.compile(
    r"\b(?:let's\s+(?:start|begin|move\s+on\s+to|do|work\s+on|switch\s+to)|"
    r"we're\s+going\s+to\s+(?:start|do|work\s+on)|now\s+i'm\s+going\s+to|"
    r"go\s+ahead\s+and\s+start|chalo\s+ab|shuru\s+karte)\b",
    re.IGNORECASE,
)

_STOP_TRANSITION_RE = re.compile(
    r"\b(?:we're\s+done\s+with\s+that|all\s+done\s+with|let's\s+stop\s+there|"
    r"good[,\s]+relax\s+there[,\s]+we're\s+finished|wrap\s+up\s+this\s+exercise|"
    r"bas\s+ab\s+rukte\s+hain)\b",
    re.IGNORECASE,
)

_NEGATED_OR_FUTURE_PLAN_RE = re.compile(
    r"\b(?:next\s+week\s+we\s+will|at\s+home\s+do|avoid|don't\s+do|skip)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ServiceBoundaryProposal:
    """Proposed service timer start or stop anchored to exact speech `timestamp_ms`."""

    kind: Literal["propose_start", "propose_stop"]
    cpt_code: str | None
    label: str | None
    is_timed: bool
    timestamp_ms: int
    evidence_segment_id: str
    evidence_quote: str


@dataclass(frozen=True, slots=True)
class SilenceCheckPrompt:
    """Gentle 5-minute silence check for an active running timed service."""

    service_id: str
    cpt_code: str
    silence_ms: int
    prompt_text: str


def detect_clinician_service_boundary(
    *,
    speaker_role: SpeakerRole,
    discipline: Discipline,
    segment_id: str,
    segment_start_ms: int,
    text: str,
    previous_text: str = "",
    running_cpt_code: str | None = None,
) -> list[ServiceBoundaryProposal]:
    """Detect service start or stop proposals strictly on `CLINICIAN` turns."""
    # Safeguard #1: Hard gate — never classify patient/unknown turns!
    if speaker_role != SpeakerRole.CLINICIAN:
        return []

    if _NEGATED_OR_FUTURE_PLAN_RE.search(text):
        return []

    combined_ctx = f"{previous_text} {text}".strip()
    proposals: list[ServiceBoundaryProposal] = []

    matched_concept: str | None = None
    for regex, concept in _SERVICE_SPEECH_PATTERNS:
        if regex.search(text) or (_START_CUE_RE.search(text) and regex.search(combined_ctx)):
            matched_concept = concept
            break

    if matched_concept is not None:
        cpt_code, label, is_timed, allowed = SERVICE_CONCEPT_TO_CPT[matched_concept]
        if discipline in allowed or discipline == Discipline.PHYSICIAN:
            if cpt_code != running_cpt_code:
                proposals.append(
                    ServiceBoundaryProposal(
                        kind="propose_start",
                        cpt_code=cpt_code,
                        label=label,
                        is_timed=is_timed,
                        timestamp_ms=segment_start_ms,
                        evidence_segment_id=segment_id,
                        evidence_quote=text.strip()[:160],
                    )
                )
        return proposals

    if running_cpt_code is not None and _STOP_TRANSITION_RE.search(text):
        proposals.append(
            ServiceBoundaryProposal(
                kind="propose_stop",
                cpt_code=running_cpt_code,
                label=None,
                is_timed=True,
                timestamp_ms=segment_start_ms,
                evidence_segment_id=segment_id,
                evidence_quote=text.strip()[:160],
            )
        )

    return proposals


def check_five_minute_silence(
    *,
    running_service_id: str | None,
    running_cpt_code: str | None,
    last_clinician_speech_ms: int,
    now_ms: int,
    threshold_ms: int = SILENCE_GENTLE_CHECK_MS,
) -> SilenceCheckPrompt | None:
    """Return a gentle prompt if >= 5 minutes of clinician silence elapsed (never auto-stops)."""
    if running_service_id is None or running_cpt_code is None:
        return None
    silence_ms = now_ms - last_clinician_speech_ms
    if silence_ms < threshold_ms:
        return None
    return SilenceCheckPrompt(
        service_id=running_service_id,
        cpt_code=running_cpt_code,
        silence_ms=silence_ms,
        prompt_text=f"Still performing {running_cpt_code}? Tap to keep running or close timer.",
    )

"""Clause-scoped clinical ConText assertion, experiencer, and eligibility resolver.

Implements LLD v2.0 Section 4.6 & Section 5 Eligibility Matrix across English and
Roman-Urdu (including Urdu SOV post-negation like `"ghutna mein sujan nahi hai"`):
  - `AFFIRMED` + `patient`    -> `eligible = True`
  - `QUERIED` (clinician `?`) -> `eligible = False` (held in `PendingQuestions`)
  - `NEGATED`                 -> `eligible = False`
  - `UNCERTAIN`               -> `eligible = False` (`worth_checking = True`)
  - `HYPOTHETICAL`            -> `eligible = False`
  - `HISTORICAL` + `patient`  -> `eligible = False` (`z_code_candidate = "personal_history"`)
  - `AFFIRMED` + `family`     -> `eligible = False` (`z_code_candidate = "family_history"`)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

from anamnesis.domain.enums import CtxStatus, SpeakerRole
from anamnesis.nlp.ner import ClauseSpan, QualifiedSpan, split_into_clauses
from anamnesis.nlp.target_rules import LateralityValue

ExperiencerValue = Literal["patient", "family", "other"]
ZCodeCandidate = Literal["personal_history", "family_history"] | None

# Clinician question starters (when smart_format missed `?` or in auxiliary-initial form)
_QUESTION_START_RE = re.compile(
    r"^\s*(?:any|do|does|did|have|has|had|are|is|was|were|can|could|would|"
    r"what|where|when|how|kya)\b",
    re.IGNORECASE,
)

# Late negation overrides historical ("used to hurt, not anymore" -> NEGATED)
_LATE_NEGATION_RE = re.compile(
    r"\b(?:not\s+anymore|no\s+longer|gone\s+now|went\s+away|completely\s+resolved|"
    r"has\s+resolved|subsided|ab\s+nahi|khatam\s+ho\s+gaya)\b",
    re.IGNORECASE,
)

# Clause-local negation cues (English pre/post + Roman-Urdu SOV post-modifiers)
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|none|neither|without|denies|denied|negative\s+for|free\s+of|"
    r"ruled\s+out|nothing\s+like|absent|zero|nahi|nahin|bilkul\s+nahi)\b",
    re.IGNORECASE,
)

# Self-correction negation of a qualifier ONLY ("not the right knee, the left")
_SIDE_CORRECTION_ONLY_RE = re.compile(
    r"\b(?:not\s+(?:the\s+)?(?:right|left)|(?:right|left|seedha|dahina|baya|ulta)\s+nahi)\b",
    re.IGNORECASE,
)

_HYPOTHETICAL_RE = re.compile(
    r"\b(?:if\s+(?:it|you|the|there|pain|swelling)|in\s+case|should\s+you\s+develop|"
    r"watch\s+(?:out\s+)?for|call\s+(?:us|the\s+clinic)\s+if|return\s+if|"
    r"would\s+hurt\s+if|agar)\b",
    re.IGNORECASE,
)

_UNCERTAIN_RE = re.compile(
    r"\b(?:maybe|possibly|perhaps|might\s+(?:be|have)|could\s+be|not\s+sure|unsure|"
    r"hard\s+to\s+tell|wonder\s+if|probable|suspected|shayad|pata\s+nahi)\b",
    re.IGNORECASE,
)

_HISTORICAL_RE = re.compile(
    r"\b(?:history\s+of|in\s+the\s+past|years?\s+ago|months?\s+ago|childhood|"
    r"previously|prior\s+to|back\s+in\s+(?:19|20)\d{2}|used\s+to|pehle\s+tha|purana)\b",
    re.IGNORECASE,
)

_FAMILY_EXPERIENCER_RE = re.compile(
    r"\b(?:mother|mom|father|dad|sister|brother|parent|parents|grandmother|grandfather|"
    r"aunt|uncle|family\s+history|runs\s+in\s+(?:my|the)\s+family|anyone\s+in\s+your\s+family|"
    r"ammi|abbu|walid|walida|khandan)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ResolvedEntity:
    """Clinical entity with resolved ConText status, experiencer, qualifiers, and eligibility."""

    segment_id: str
    char_start: int
    char_end: int
    span_text: str
    label: Literal["PROBLEM", "SYMPTOM", "SERVICE"]
    canonical: str
    body_site: str | None
    laterality: LateralityValue
    ctx_status: CtxStatus
    experiencer: ExperiencerValue
    eligible: bool
    worth_checking: bool = False
    z_code_candidate: ZCodeCandidate = None
    resolved_by_segment_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["ctx_status"] = self.ctx_status.value
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ResolvedEntity:
        return cls(
            segment_id=str(raw["segment_id"]),
            char_start=int(raw["char_start"]),
            char_end=int(raw["char_end"]),
            span_text=str(raw["span_text"]),
            label=raw["label"],
            canonical=str(raw["canonical"]),
            body_site=raw.get("body_site"),
            laterality=raw.get("laterality", "unspecified"),
            ctx_status=CtxStatus(str(raw["ctx_status"])),
            experiencer=raw.get("experiencer", "patient"),
            eligible=bool(raw["eligible"]),
            worth_checking=bool(raw.get("worth_checking", False)),
            z_code_candidate=raw.get("z_code_candidate"),
            resolved_by_segment_id=raw.get("resolved_by_segment_id"),
        )


def compute_eligibility(
    label: Literal["PROBLEM", "SYMPTOM", "SERVICE"],
    ctx_status: CtxStatus,
    experiencer: ExperiencerValue,
) -> tuple[bool, bool, ZCodeCandidate]:
    """Return `(eligible, worth_checking, z_code_candidate)` per LLD Section 5 table."""
    if label == "SERVICE":
        return (ctx_status == CtxStatus.AFFIRMED, False, None)
    if ctx_status == CtxStatus.UNCERTAIN:
        return (False, True, None)
    if ctx_status == CtxStatus.HISTORICAL and experiencer == "patient":
        return (False, False, "personal_history")
    if ctx_status == CtxStatus.AFFIRMED and experiencer == "family":
        return (False, False, "family_history")
    if ctx_status == CtxStatus.AFFIRMED and experiencer == "patient":
        return (True, False, None)
    return (False, False, None)


def is_clinician_question(clause_text: str, full_turn_text: str) -> bool:
    """Return True if the clinician clause or turn asks a diagnostic question."""
    if "?" in clause_text or full_turn_text.rstrip().endswith("?"):
        return True
    return bool(_QUESTION_START_RE.search(clause_text))


def _resolve_clause_assertion(
    clause_text: str,
    full_turn_text: str,
    speaker_role: SpeakerRole,
    span_label: Literal["PROBLEM", "SYMPTOM", "SERVICE"],
) -> tuple[CtxStatus, ExperiencerValue]:
    experiencer: ExperiencerValue = (
        "family"
        if (
            _FAMILY_EXPERIENCER_RE.search(clause_text)
            or _FAMILY_EXPERIENCER_RE.search(full_turn_text)
        )
        else "patient"
    )

    if span_label == "SERVICE":
        if _NEGATION_RE.search(clause_text) or _HYPOTHETICAL_RE.search(clause_text):
            return CtxStatus.NEGATED, experiencer
        return CtxStatus.AFFIRMED, experiencer

    # Clinician questions enter QUERIED state so PendingQuestions holds them for the reply
    if speaker_role == SpeakerRole.CLINICIAN and is_clinician_question(clause_text, full_turn_text):
        return CtxStatus.QUERIED, experiencer

    # Late negation ("used to hurt, not anymore") beats historical cues
    if _LATE_NEGATION_RE.search(clause_text) or _LATE_NEGATION_RE.search(full_turn_text):
        return CtxStatus.NEGATED, experiencer

    # Check negation inside this clause (ignoring pure side-flip phrases like "not the right")
    cleaned_for_neg = _SIDE_CORRECTION_ONLY_RE.sub("", clause_text)
    # Also do not treat "can't lift" / "cannot lift" as negating the limitation itself!
    cleaned_for_neg = re.sub(
        r"\b(?:can't|cannot)\s+lift\b", "unable_to_lift", cleaned_for_neg, flags=re.IGNORECASE
    )
    if _NEGATION_RE.search(cleaned_for_neg):
        return CtxStatus.NEGATED, experiencer

    if _HYPOTHETICAL_RE.search(clause_text):
        return CtxStatus.HYPOTHETICAL, experiencer

    if _UNCERTAIN_RE.search(clause_text):
        return CtxStatus.UNCERTAIN, experiencer

    if _HISTORICAL_RE.search(clause_text):
        return CtxStatus.HISTORICAL, experiencer

    return CtxStatus.AFFIRMED, experiencer


def resolve_turn_entities(
    *,
    segment_id: str,
    text: str,
    speaker_role: SpeakerRole,
    qualified_spans: list[QualifiedSpan],
    clauses: list[ClauseSpan] | None = None,
) -> list[ResolvedEntity]:
    """Resolve within-turn clause ConText status, experiencer, and eligibility."""
    active_clauses = clauses if clauses is not None else split_into_clauses(text)
    clause_map = {c.index: c.text for c in active_clauses}

    resolved: list[ResolvedEntity] = []
    for sp in qualified_spans:
        clause_text = clause_map.get(sp.clause_index, text)
        ctx_status, experiencer = _resolve_clause_assertion(
            clause_text=clause_text,
            full_turn_text=text,
            speaker_role=speaker_role,
            span_label=sp.label,
        )
        eligible, worth_checking, z_cand = compute_eligibility(sp.label, ctx_status, experiencer)
        resolved.append(
            ResolvedEntity(
                segment_id=segment_id,
                char_start=sp.char_start,
                char_end=sp.char_end,
                span_text=sp.span_text,
                label=sp.label,
                canonical=sp.canonical,
                body_site=sp.body_site,
                laterality=sp.laterality,
                ctx_status=ctx_status,
                experiencer=experiencer,
                eligible=eligible,
                worth_checking=worth_checking,
                z_code_candidate=z_cand,
            )
        )
    return resolved

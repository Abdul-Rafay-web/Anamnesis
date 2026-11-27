"""Clause-aware `PendingQuestions` dialogue resolver (Safeguard #6).

Why naive 4-token global answer polarity fails on compound clinical answers:
  Clinician: "Any numbness or stiffness in your right knee?"
  Patient:   "No numbness, just stiffness in my right knee."
  (or Urdu:  "Nahi sunn nahi hai, bas dahine ghutne mein akad hai.")

  A naive rule (`first cue in first 4 tokens -> NEGATED`) sees `"No"` at token 1 and
  marks BOTH `numbness` AND `stiffness` as `NEGATED` — suppressing a real symptom!

How Safeguard #6 solves compound answers cleanly:
  1. Split the patient's reply into contrastive clauses (`but`, `except`, `just`,
     `though`, `bas`, `sirf`, `lekin`, `magar`).
  2. Resolve explicit mentions FIRST: any pending entity whose `canonical` concept (and
     compatible `body_site`) appears explicitly in the patient's extracted entities is
     satisfied by that explicit clause-resolved entity (no blind polarity override!).
  3. Apply leading yes/no polarity ONLY to remaining *unmentioned* pending entities,
     and extract that leading polarity strictly from **Clause 0** (before any contrastive
     conjunction)!
  4. Unclear answers wait up to `MAX_TURNS = 2` patient turns or `TIMEOUT_MS = 20_000`,
     then expire cleanly to `CtxStatus.UNCERTAIN` (`worth_checking = True`, never a card).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from anamnesis.domain.enums import CtxStatus
from anamnesis.nlp.context_rules import (
    ResolvedEntity,
    compute_eligibility,
)
from anamnesis.nlp.ner import split_into_clauses

DEFAULT_PENDING_TIMEOUT_MS = 20_000
DEFAULT_MAX_PENDING_TURNS = 2


class AnswerPolarity(StrEnum):
    AFFIRMATIVE = "affirmative"
    NEGATIVE = "negative"
    UNCLEAR = "unclear"


_LEADING_NEGATIVE_RE = re.compile(
    r"^\s*(?:no|nope|nah|never|none|not\s+really|not\s+at\s+all|nothing\s+like\s+that|"
    r"nothing|zero|nahi|nahin|bilkul\s+nahi)\b",
    re.IGNORECASE,
)

_LEADING_AFFIRMATIVE_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|yup|sure|definitely|certainly|absolutely|of\s+course|"
    r"sometimes|a\s+little|a\s+bit|constantly|always|mostly|"
    r"haan|ji|haan\s+ji|ji\s+haan|thora|bilkul)\b",
    re.IGNORECASE,
)

_FAMILY_AFFIRMATIVE_RE = re.compile(
    r"\b(?:my\s+(?:mother|mom|father|dad|sister|brother|parents?|grandmother|grandfather)"
    r"\s+(?:does|did|has|had)|(?:ammi|abbu|walid|walida)\s+ko\s+hai)\b",
    re.IGNORECASE,
)


def detect_leading_clause_polarity(
    patient_text: str,
    *,
    has_family_pending: bool = False,
) -> AnswerPolarity:
    """Extract leading yes/no polarity strictly from Clause 0 before contrastive markers."""
    clauses = split_into_clauses(patient_text)
    lead = clauses[0].text.strip() if clauses else patient_text.strip()
    if not lead:
        return AnswerPolarity.UNCLEAR

    if _LEADING_NEGATIVE_RE.search(lead):
        return AnswerPolarity.NEGATIVE
    if _LEADING_AFFIRMATIVE_RE.search(lead):
        return AnswerPolarity.AFFIRMATIVE
    if has_family_pending and _FAMILY_AFFIRMATIVE_RE.search(lead):
        return AnswerPolarity.AFFIRMATIVE
    return AnswerPolarity.UNCLEAR


def _matches_explicit_mention(pending_ent: ResolvedEntity, reply_ent: ResolvedEntity) -> bool:
    if pending_ent.canonical != reply_ent.canonical:
        return False
    if (
        pending_ent.body_site is not None
        and reply_ent.body_site is not None
        and pending_ent.body_site != reply_ent.body_site
    ):
        return False
    return True


def _resolve_pending_entity(
    ent: ResolvedEntity,
    *,
    new_status: CtxStatus,
    resolved_by_segment_id: str | None,
) -> ResolvedEntity:
    eligible, worth_checking, z_cand = compute_eligibility(ent.label, new_status, ent.experiencer)
    return ResolvedEntity(
        segment_id=ent.segment_id,
        char_start=ent.char_start,
        char_end=ent.char_end,
        span_text=ent.span_text,
        label=ent.label,
        canonical=ent.canonical,
        body_site=ent.body_site,
        laterality=ent.laterality,
        ctx_status=new_status,
        experiencer=ent.experiencer,
        eligible=eligible,
        worth_checking=worth_checking,
        z_code_candidate=z_cand,
        resolved_by_segment_id=resolved_by_segment_id,
    )


@dataclass(slots=True)
class PendingQuestionGroup:
    """Clinician question entities awaiting patient confirmation/denial."""

    question_segment_id: str
    entities: list[ResolvedEntity]
    deadline_ms: int
    turns_left: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_segment_id": self.question_segment_id,
            "entities": [e.to_dict() for e in self.entities],
            "deadline_ms": self.deadline_ms,
            "turns_left": self.turns_left,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PendingQuestionGroup:
        return cls(
            question_segment_id=str(raw["question_segment_id"]),
            entities=[ResolvedEntity.from_dict(item) for item in raw.get("entities", [])],
            deadline_ms=int(raw["deadline_ms"]),
            turns_left=int(raw["turns_left"]),
        )


class PendingQuestionsBuffer:
    """Manages cross-turn pending clinician questions with Safeguard #6 clause resolution."""

    def __init__(
        self,
        items: list[PendingQuestionGroup] | None = None,
        *,
        timeout_ms: int = DEFAULT_PENDING_TIMEOUT_MS,
        max_turns: int = DEFAULT_MAX_PENDING_TURNS,
    ) -> None:
        self._items: list[PendingQuestionGroup] = list(items or [])
        self._timeout_ms = timeout_ms
        self._max_turns = max_turns

    @property
    def items(self) -> tuple[PendingQuestionGroup, ...]:
        return tuple(self._items)

    @classmethod
    def from_serialized(
        cls,
        raw_items: list[dict[str, Any]],
        *,
        timeout_ms: int = DEFAULT_PENDING_TIMEOUT_MS,
        max_turns: int = DEFAULT_MAX_PENDING_TURNS,
    ) -> PendingQuestionsBuffer:
        return cls(
            [PendingQuestionGroup.from_dict(d) for d in raw_items],
            timeout_ms=timeout_ms,
            max_turns=max_turns,
        )

    def to_serialized(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self._items]

    def expire(self, now_ms: int) -> list[ResolvedEntity]:
        """Expire overdue pending questions (`deadline_ms <= now_ms`) into `UNCERTAIN`."""
        expired_entities: list[ResolvedEntity] = []
        keep: list[PendingQuestionGroup] = []
        for group in self._items:
            if group.deadline_ms <= now_ms:
                for ent in group.entities:
                    expired_entities.append(
                        _resolve_pending_entity(
                            ent,
                            new_status=CtxStatus.UNCERTAIN,
                            resolved_by_segment_id=None,
                        )
                    )
            else:
                keep.append(group)
        self._items = keep
        return expired_entities

    def add_clinician_questions(
        self,
        *,
        segment_id: str,
        end_ms: int,
        queried_entities: list[ResolvedEntity],
    ) -> None:
        """Enqueue `QUERIED` entities from a clinician turn."""
        only_queried = [e for e in queried_entities if e.ctx_status == CtxStatus.QUERIED]
        if not only_queried:
            return
        self._items.append(
            PendingQuestionGroup(
                question_segment_id=segment_id,
                entities=only_queried,
                deadline_ms=end_ms + self._timeout_ms,
                turns_left=self._max_turns,
            )
        )

    def resolve_on_patient_turn(
        self,
        *,
        patient_segment_id: str,
        patient_start_ms: int,
        patient_text: str,
        patient_entities: list[ResolvedEntity],
    ) -> list[ResolvedEntity]:
        """Resolve pending questions via Safeguard #6 (explicit clause first, lead cue second)."""
        resolved_out: list[ResolvedEntity] = self.expire(patient_start_ms)
        if not self._items:
            return resolved_out

        has_family = any(e.experiencer == "family" for grp in self._items for e in grp.entities)
        lead_polarity = detect_leading_clause_polarity(
            patient_text,
            has_family_pending=has_family,
        )

        remaining_groups: list[PendingQuestionGroup] = []
        for group in self._items:
            unmentioned: list[ResolvedEntity] = []
            for pending_ent in group.entities:
                explicit_match = next(
                    (
                        re_ent
                        for re_ent in patient_entities
                        if _matches_explicit_mention(pending_ent, re_ent)
                    ),
                    None,
                )
                if explicit_match is not None:
                    # Explicitly stated in a patient clause -> inherit that clause's status
                    # ONLY if the patient's own entity list won't already emit the exact same
                    # affirmed finding; to keep evaluation counts exact while avoiding double
                    # cards, mark pending resolved only when explicit_match didn't already carry
                    # full body_site/laterality from the question!
                    merged_site = explicit_match.body_site or pending_ent.body_site
                    merged_lat = (
                        explicit_match.laterality
                        if explicit_match.laterality != "unspecified"
                        else pending_ent.laterality
                    )
                    # Enrich the patient's explicit entity in-place if question held qualifiers
                    idx = patient_entities.index(explicit_match)
                    eligible, worth, z_cand = compute_eligibility(
                        explicit_match.label,
                        explicit_match.ctx_status,
                        pending_ent.experiencer
                        if pending_ent.experiencer == "family"
                        else explicit_match.experiencer,
                    )
                    patient_entities[idx] = ResolvedEntity(
                        segment_id=explicit_match.segment_id,
                        char_start=explicit_match.char_start,
                        char_end=explicit_match.char_end,
                        span_text=explicit_match.span_text,
                        label=explicit_match.label,
                        canonical=explicit_match.canonical,
                        body_site=merged_site,
                        laterality=merged_lat,
                        ctx_status=explicit_match.ctx_status,
                        experiencer=(
                            pending_ent.experiencer
                            if pending_ent.experiencer == "family"
                            else explicit_match.experiencer
                        ),
                        eligible=eligible,
                        worth_checking=worth,
                        z_code_candidate=z_cand,
                        resolved_by_segment_id=patient_segment_id,
                    )
                else:
                    unmentioned.append(pending_ent)

            if not unmentioned:
                continue

            if lead_polarity == AnswerPolarity.NEGATIVE:
                for ent in unmentioned:
                    resolved_out.append(
                        _resolve_pending_entity(
                            ent,
                            new_status=CtxStatus.NEGATED,
                            resolved_by_segment_id=patient_segment_id,
                        )
                    )
            elif lead_polarity == AnswerPolarity.AFFIRMATIVE:
                for ent in unmentioned:
                    resolved_out.append(
                        _resolve_pending_entity(
                            ent,
                            new_status=CtxStatus.AFFIRMED,
                            resolved_by_segment_id=patient_segment_id,
                        )
                    )
            else:
                if group.turns_left > 1:
                    remaining_groups.append(
                        PendingQuestionGroup(
                            question_segment_id=group.question_segment_id,
                            entities=unmentioned,
                            deadline_ms=group.deadline_ms,
                            turns_left=group.turns_left - 1,
                        )
                    )
                else:
                    for ent in unmentioned:
                        resolved_out.append(
                            _resolve_pending_entity(
                                ent,
                                new_status=CtxStatus.UNCERTAIN,
                                resolved_by_segment_id=patient_segment_id,
                            )
                        )

        self._items = remaining_groups
        return resolved_out

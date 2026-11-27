"""Unified single-pass clinical NER behind a pluggable `NERExtractor` protocol (<5ms CPU).

Implements LLD v2.0 Section 4.5 ("NER — Three layers, merged"):
  1. Pluggable `NERExtractor` protocol so scispaCy (`en_ner_bc5cdr_md`), `TargetMatcher`
     rules, and Phase 7's quantized ONNX `Bio_ClinicalBERT` tagger sit behind one clean
     interface.
  2. Deterministic overlap resolution:
     - Longest character span wins on overlap.
     - `source="model"` beats `source="rule"` on exact equal length.
  3. Clause-scoped qualifier attachment:
     - `BODY_SITE` and `LATERALITY` spans attach strictly to the nearest `PROBLEM`,
       `SYMPTOM`, or `SERVICE` inside the **same contrastive clause** so qualifiers never
       bleed across `"No pain in my left hip, just aching in my right knee"`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from anamnesis.nlp.target_rules import (
    ALL_TARGET_PATTERNS,
    EntityLabel,
    LateralityValue,
    TargetPattern,
)

# Contrastive & punctuation boundaries used to prevent cross-clause qualifier bleed
CLAUSE_SPLIT_RE = re.compile(
    r"(?:[;.?!]+|,\s*(?=\b(?:but|except|just|though|however|although|yet|instead|"
    r"bas|sirf|lekin|magar|albata)\b)|\s+\b(?:but|except|though|however|although|"
    r"lekin|magar|albata)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ClauseSpan:
    """Character-offset slice of a single conversational clause."""

    index: int
    char_start: int
    char_end: int
    text: str


@dataclass(frozen=True, slots=True)
class RawSpan:
    """Unmerged candidate span produced by an NER model or rule matcher."""

    char_start: int
    char_end: int
    span_text: str
    label: EntityLabel
    canonical: str
    default_body_site: str | None = None
    default_laterality: LateralityValue = "unspecified"
    source: Literal["model", "rule"] = "rule"


@dataclass(frozen=True, slots=True)
class QualifiedSpan:
    """Merged clinical finding/service with attached same-clause `body_site` & `laterality`."""

    char_start: int
    char_end: int
    span_text: str
    label: Literal["PROBLEM", "SYMPTOM", "SERVICE"]
    canonical: str
    body_site: str | None
    laterality: LateralityValue
    clause_index: int
    source: Literal["model", "rule"]


class NERExtractor(Protocol):
    """Pluggable fast-path clinical NER interface."""

    def extract_spans(self, text: str) -> list[RawSpan]: ...
    def extract_qualified(self, text: str) -> list[QualifiedSpan]: ...


def split_into_clauses(text: str) -> list[ClauseSpan]:
    """Split a turn into clauses on punctuation and English/Roman-Urdu contrastive markers."""
    if not text:
        return []
    clauses: list[ClauseSpan] = []
    last_idx = 0
    clause_num = 0

    for match in CLAUSE_SPLIT_RE.finditer(text):
        # Keep contrastive cue word inside the NEW clause so ConText/polarity sees it
        split_at = match.start()
        sep_text = match.group(0)
        # Include trailing punctuation (e.g., '.', '?') at the end of the current clause
        punct_prefix_len = len(sep_text) - len(sep_text.lstrip(";.?!,"))
        end_of_prev = split_at + punct_prefix_len
        chunk = text[last_idx:end_of_prev]
        if chunk.strip():
            clauses.append(
                ClauseSpan(
                    index=clause_num,
                    char_start=last_idx,
                    char_end=end_of_prev,
                    text=chunk,
                )
            )
            clause_num += 1
        last_idx = end_of_prev

    tail = text[last_idx:]
    if tail.strip():
        clauses.append(
            ClauseSpan(
                index=clause_num,
                char_start=last_idx,
                char_end=len(text),
                text=tail,
            )
        )
    return clauses


def merge_overlapping_spans(spans: list[RawSpan]) -> list[RawSpan]:
    """Longest span wins on overlap; `source='model'` beats `source='rule'` at equal length."""
    ordered = sorted(
        spans,
        key=lambda s: (
            -(s.char_end - s.char_start),
            0 if s.source == "model" else 1,
            s.char_start,
        ),
    )
    kept: list[RawSpan] = []
    for cand in ordered:
        if any(
            not (cand.char_end <= ex.char_start or cand.char_start >= ex.char_end) for ex in kept
        ):
            continue
        kept.append(cand)
    kept.sort(key=lambda s: s.char_start)
    return kept


def _clause_index_for(pos: int, clauses: list[ClauseSpan]) -> int:
    for cl in clauses:
        if cl.char_start <= pos < cl.char_end:
            return cl.index
    return clauses[-1].index if clauses else 0


def _span_distance(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    if a_end <= b_start:
        return b_start - a_end
    if b_end <= a_start:
        return a_start - b_end
    return 0


def attach_clause_qualifiers(
    merged: list[RawSpan],
    clauses: list[ClauseSpan],
) -> list[QualifiedSpan]:
    """Attach `BODY_SITE` and `LATERALITY` to the nearest anchor in the same clause."""
    anchors: list[tuple[int, RawSpan]] = []
    sites_by_clause: dict[int, list[RawSpan]] = {}
    lats_by_clause: dict[int, list[RawSpan]] = {}

    for sp in merged:
        cidx = _clause_index_for(sp.char_start, clauses)
        if sp.label in {"PROBLEM", "SYMPTOM", "SERVICE"}:
            anchors.append((cidx, sp))
        elif sp.label == "BODY_SITE":
            sites_by_clause.setdefault(cidx, []).append(sp)
        elif sp.label == "LATERALITY":
            lats_by_clause.setdefault(cidx, []).append(sp)

    qualified: list[QualifiedSpan] = []
    for cidx, anchor in anchors:
        body_site = anchor.default_body_site
        clause_sites = sites_by_clause.get(cidx, [])
        if clause_sites:
            nearest_site = min(
                clause_sites,
                key=lambda s: _span_distance(
                    anchor.char_start, anchor.char_end, s.char_start, s.char_end
                ),
            )
            body_site = nearest_site.canonical

        laterality: LateralityValue = anchor.default_laterality
        clause_lats = lats_by_clause.get(cidx, [])
        if clause_lats:
            nearest_lat = min(
                clause_lats,
                key=lambda s: _span_distance(
                    anchor.char_start, anchor.char_end, s.char_start, s.char_end
                ),
            )
            laterality = nearest_lat.default_laterality

        anchor_label: Literal["PROBLEM", "SYMPTOM", "SERVICE"] = (
            "PROBLEM"
            if anchor.label == "PROBLEM"
            else ("SERVICE" if anchor.label == "SERVICE" else "SYMPTOM")
        )
        qualified.append(
            QualifiedSpan(
                char_start=anchor.char_start,
                char_end=anchor.char_end,
                span_text=anchor.span_text,
                label=anchor_label,
                canonical=anchor.canonical,
                body_site=body_site,
                laterality=laterality,
                clause_index=cidx,
                source=anchor.source,
            )
        )
    return qualified


class FastClinicalNERExtractor:
    """Sub-millisecond compiled clinical + conversational + bilingual NER extractor."""

    def __init__(
        self,
        patterns: tuple[TargetPattern, ...] = ALL_TARGET_PATTERNS,
        *,
        spacy_nlp: Any | None = None,
    ) -> None:
        self._spacy_nlp = spacy_nlp
        self._compiled: list[tuple[re.Pattern[str], TargetPattern]] = [
            (
                re.compile(rf"\b{re.escape(pat.phrase)}\b", re.IGNORECASE),
                pat,
            )
            for pat in patterns
        ]

    def extract_spans(self, text: str) -> list[RawSpan]:
        raw: list[RawSpan] = []
        for regex, pat in self._compiled:
            for m in regex.finditer(text):
                raw.append(
                    RawSpan(
                        char_start=m.start(),
                        char_end=m.end(),
                        span_text=m.group(0),
                        label=pat.label,
                        canonical=pat.canonical,
                        default_body_site=pat.default_body_site,
                        default_laterality=pat.default_laterality,
                        source=pat.source,
                    )
                )

        if self._spacy_nlp is not None:
            doc = self._spacy_nlp(text)
            for ent in getattr(doc, "ents", ()):
                ent_label = str(getattr(ent, "label_", "")).upper()
                if ent_label in {"DISEASE", "PROBLEM"}:
                    raw.append(
                        RawSpan(
                            char_start=int(ent.start_char),
                            char_end=int(ent.end_char),
                            span_text=str(ent.text),
                            label="PROBLEM",
                            canonical=str(ent.text).lower(),
                            source="model",
                        )
                    )

        return merge_overlapping_spans(raw)

    def extract_qualified(self, text: str) -> list[QualifiedSpan]:
        clauses = split_into_clauses(text)
        merged = self.extract_spans(text)
        return attach_clause_qualifiers(merged, clauses)

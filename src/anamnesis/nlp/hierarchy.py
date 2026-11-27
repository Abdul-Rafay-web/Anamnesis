"""Deterministic ICD-10-CM hierarchy pruner and laterality specificity guard.

Implements LLD v2.0 Section 6 ("Hierarchy"):
  1. Ancestor/Descendant Pruning: When both a parent code (e.g., `M25.5` or `E11`) and a
     more specific child code (e.g., `M25.561` or `E11.40`) qualify in the candidate list,
     keep the specific child and drop the generic ancestor.
  2. Laterality Specificity Guard:
     - If patient explicitly stated `"right"`, drop contradicting `"left"` / `"bilateral"`
       codes in the same 3-character ICD-10 category (and vice versa for `"left"`).
     - If patient did NOT state laterality (`"unspecified"`), prefer `"unspecified"` codes
       over guessing `"right"` or `"left"` when an unspecified sibling exists!
"""

from __future__ import annotations

import re

from anamnesis.nlp.retrieve import RetrievedCandidate
from anamnesis.nlp.target_rules import LateralityValue

_RIGHT_RE = re.compile(r"\bright\b", re.IGNORECASE)
_LEFT_RE = re.compile(r"\bleft\b", re.IGNORECASE)
_BILAT_RE = re.compile(r"\bbilateral\b", re.IGNORECASE)
_UNSPEC_RE = re.compile(r"\bunspecified\b", re.IGNORECASE)


def infer_code_laterality(label: str) -> LateralityValue | None:
    """Infer whether an ICD-10-CM code label specifies right, left, bilateral, or unspec."""
    has_right = bool(_RIGHT_RE.search(label))
    has_left = bool(_LEFT_RE.search(label))
    has_bilat = bool(_BILAT_RE.search(label))
    if has_bilat or (has_right and has_left):
        return "bilateral"
    if has_right:
        return "right"
    if has_left:
        return "left"
    if _UNSPEC_RE.search(label):
        return "unspecified"
    return None


def _icd_prefix(code: str) -> str:
    return code.split(".", 1)[0][:3].upper()


def _is_ancestor_code(ancestor: str, descendant: str) -> bool:
    if ancestor == descendant:
        return False
    a_clean = ancestor.replace(".", "").upper()
    d_clean = descendant.replace(".", "").upper()
    return d_clean.startswith(a_clean) and len(d_clean) > len(a_clean)


def prune_hierarchy_and_laterality(
    candidates: list[RetrievedCandidate],
    *,
    spoken_laterality: LateralityValue,
) -> list[RetrievedCandidate]:
    """Prune ancestor codes and enforce strict laterality compatibility."""
    if not candidates:
        return []

    # Step 1: Filter contradicting laterality codes
    lat_filtered: list[RetrievedCandidate] = []
    # Group by 3-char ICD category to check if an unspecified sibling exists
    categories_with_unspec: set[str] = set()
    categories_with_exact_side: set[str] = set()

    for cand in candidates:
        cat = _icd_prefix(cand.code)
        c_lat = infer_code_laterality(cand.label)
        if c_lat == "unspecified":
            categories_with_unspec.add(cat)
        if c_lat == spoken_laterality and spoken_laterality != "unspecified":
            categories_with_exact_side.add(cat)

    for cand in candidates:
        cat = _icd_prefix(cand.code)
        c_lat = infer_code_laterality(cand.label)

        if spoken_laterality == "right":
            if c_lat in {"left", "bilateral"}:
                continue
            if c_lat == "unspecified" and cat in categories_with_exact_side:
                continue
        elif spoken_laterality == "left":
            if c_lat in {"right", "bilateral"}:
                continue
            if c_lat == "unspecified" and cat in categories_with_exact_side:
                continue
        elif spoken_laterality == "bilateral":
            if c_lat in {"right", "left"} and (
                cat in categories_with_exact_side or cat in categories_with_unspec
            ):
                continue
        else:
            # Spoken laterality is unspecified: never guess side if unspec sibling exists
            if c_lat in {"right", "left", "bilateral"} and cat in categories_with_unspec:
                continue

        lat_filtered.append(cand)

    working = lat_filtered if lat_filtered else candidates

    # Step 2: Prune generic ancestor codes whenever a more specific child is present
    codes_present = [c.code for c in working]
    pruned: list[RetrievedCandidate] = [
        cand
        for cand in working
        if not any(_is_ancestor_code(cand.code, other) for other in codes_present)
    ]
    return pruned

"""Bilingual Roman-Urdu / English ASR homophone guard (Safeguard #5).

Why this exists:
  In outpatient clinics serving bilingual South Asian / Pakistani patients, visits
  constantly code-switch between English and Roman-Urdu:
    Clinician: "Any numbness or tingling down the leg?"
    Patient:   "Nahi, bas ghutna mein thora dard hai."
  When Deepgram Nova-3 Medical runs in `language=en` with clinic keyterms, two failure
  modes happen if we leave raw ASR tokens unguarded:
    1. Spelling variation: ASR outputs `"nahee"`, `"nahin"`, `"sujaan"`, or `"chakar"`
       which downstream clause-polarity / NER rules miss if they only match `"nahi"`.
    2. Split-token homophones under low acoustic confidence: ASR splits `"nahi"` into
       `"nah he"` / `"na hi"`, or `"haan ji"` into `"ha gee"`.
  At the same time, we MUST NEVER corrupt genuine English clinical words (`"knee"`,
  `"hard"`, `"ache"`, `"bar"`)! Therefore:
    - Unambiguous Roman-Urdu spelling variants normalize unconditionally.
    - Split two-word phonetic collisions normalize only when mean word confidence is
      below `_HOMOPHONE_CONF_CEILING` (0.82) or adjacent to another Urdu cue.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_PUNCT_STRIP_RE = re.compile(r"^[^\w']+|[^\w']+$")
_HOMOPHONE_CONF_CEILING = 0.82

# Canonical Roman-Urdu clinical & polarity vocabulary tracked across Anamnesis
CANONICAL_URDU_CUES: frozenset[str] = frozenset(
    {
        "nahi",  # no / negation
        "haan",  # yes / affirmation
        "ji",  # polite yes / honorific
        "dard",  # pain / ache
        "sujan",  # swelling / edema
        "chakkar",  # dizziness / vertigo
        "kamar",  # lower back
        "ghutna",  # knee
        "gardan",  # neck
        "kandha",  # shoulder
        "sunn",  # numb / numbness
        "kamzori",  # weakness
        "bas",  # only / just (contrastive)
        "sirf",  # only (contrastive)
        "lekin",  # but (contrastive)
        "magar",  # however / but (contrastive)
    }
)

# Unambiguous Roman-Urdu orthographic variants -> canonical token (zero English collision)
_UNAMBIGUOUS_SPELLING_MAP: dict[str, str] = {
    "nahee": "nahi",
    "nahii": "nahi",
    "nahin": "nahi",
    "naheen": "nahi",
    "haa": "haan",
    "hanji": "haan ji",
    "haanji": "haan ji",
    "jee": "ji",
    "sujaan": "sujan",
    "soojan": "sujan",
    "chakar": "chakkar",
    "chukkar": "chakkar",
    "ghutne": "ghutna",
    "ghutnay": "ghutna",
    "kamzor": "kamzori",
}

# Two-token English ASR phonetic splits -> canonical Roman-Urdu (applied under low conf or Urdu ctx)
_LOW_CONF_BIGRAM_COLLISIONS: dict[tuple[str, str], str] = {
    ("nah", "he"): "nahi",
    ("na", "he"): "nahi",
    ("na", "hi"): "nahi",
    ("ha", "ji"): "haan ji",
    ("ha", "gee"): "haan ji",
    ("gee", "haan"): "ji haan",
    ("chak", "car"): "chakkar",
    ("chuck", "her"): "chakkar",
    ("sue", "jan"): "sujan",
}


@dataclass(frozen=True, slots=True)
class GuardedWord:
    """Single word with optional punctuated surface form and acoustic confidence."""

    word: str
    punctuated_word: str
    confidence: float


@dataclass(frozen=True, slots=True)
class BilingualGuardResult:
    """Normalized transcript text and canonical Roman-Urdu cues found in the turn."""

    text: str
    urdu_cues: tuple[str, ...]


def _split_affixes(surface: str) -> tuple[str, str, str]:
    """Split leading/trailing punctuation (`'Nahi,' -> ('', 'Nahi', ',')`)."""
    stripped = _PUNCT_STRIP_RE.sub("", surface)
    if not stripped:
        return "", surface, ""
    start = surface.find(stripped)
    prefix = surface[:start]
    suffix = surface[start + len(stripped) :]
    return prefix, stripped, suffix


def _apply_case(template: str, replacement: str) -> str:
    if template[:1].isupper() and not template.isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def guard_bilingual_turn(words: list[GuardedWord]) -> BilingualGuardResult:
    """Normalize Roman-Urdu variants/homophones safely without corrupting English words."""
    if not words:
        return BilingualGuardResult(text="", urdu_cues=())

    # Pass 1: Check whether any unambiguous Urdu cue appears in the utterance
    raw_lowers = [_PUNCT_STRIP_RE.sub("", w.word).lower() for w in words]
    has_urdu_context = any(
        tok in CANONICAL_URDU_CUES or tok in _UNAMBIGUOUS_SPELLING_MAP for tok in raw_lowers
    )

    out_tokens: list[str] = []
    detected: list[str] = []
    idx = 0
    n = len(words)

    while idx < n:
        cur = words[idx]
        prefix, core, suffix = _split_affixes(cur.punctuated_word or cur.word)
        lower = core.lower()

        # Check 2-token low-confidence English homophone collision first
        if idx + 1 < n:
            nxt = words[idx + 1]
            _, next_core, next_suffix = _split_affixes(nxt.punctuated_word or nxt.word)
            pair = (lower, next_core.lower())
            mean_conf = (cur.confidence + nxt.confidence) / 2.0
            if pair in _LOW_CONF_BIGRAM_COLLISIONS and (
                mean_conf <= _HOMOPHONE_CONF_CEILING or has_urdu_context
            ):
                canonical = _LOW_CONF_BIGRAM_COLLISIONS[pair]
                out_tokens.append(f"{prefix}{_apply_case(core, canonical)}{next_suffix}")
                for part in canonical.split():
                    if part in CANONICAL_URDU_CUES and part not in detected:
                        detected.append(part)
                idx += 2
                continue

        # Check 1-token unambiguous Roman-Urdu spelling variant
        if lower in _UNAMBIGUOUS_SPELLING_MAP:
            canonical = _UNAMBIGUOUS_SPELLING_MAP[lower]
            out_tokens.append(f"{prefix}{_apply_case(core, canonical)}{suffix}")
            for part in canonical.split():
                if part in CANONICAL_URDU_CUES and part not in detected:
                    detected.append(part)
            idx += 1
            continue

        if lower in CANONICAL_URDU_CUES and lower not in detected:
            detected.append(lower)

        out_tokens.append(cur.punctuated_word or cur.word)
        idx += 1

    return BilingualGuardResult(
        text=" ".join(t for t in out_tokens if t).strip(),
        urdu_cues=tuple(detected),
    )

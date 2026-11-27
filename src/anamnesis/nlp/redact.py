"""Session-consistent zero-raw-PHI redactor powered by HMAC-SHA256 + optional Presidio.

How session-consistent pseudonymization works without storing raw names in Redis:
  1. Detect PII/PHI spans: Pakistani CNICs, US SSNs, local/international phone numbers,
     emails, MRNs, DOBs, and contextually introduced person names (plus optional
     Microsoft Presidio recognizers when `presidio-analyzer` is installed).
  2. For each detected span `(category, surface)`:
     - Normalize `surface` (lowercase, collapsed whitespace, stripped punctuation).
     - Compute `digest = HMAC_SHA256(session_dek, f"{category}:{normalized}")[:32]`.
     - Look up `digest` inside Redis hash `anamnesis:redact:{session_id}` (or local map):
       * If seen earlier in this visit -> reuse exact placeholder (e.g., `<PERSON_1>`).
       * Otherwise -> assign next counter `<PERSON_2>` via atomic Lua and store ONLY
         `digest -> <PERSON_2>` (TTL 6h).
  Result: `"Ahmad"` becomes `<PERSON_1>` in Turn 1 and `<PERSON_1>` again in Turn 35,
  `"Fatima"` becomes `<PERSON_2>`, and **zero plaintext names ever touch Redis or logs**!
"""

from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from typing import Any, Protocol
from uuid import UUID

DEFAULT_REDACT_TTL_SECONDS = 6 * 3600  # 6 hours

# KEYS[1] = hash key `anamnesis:redact:{session_id}`
# KEYS[2] = counter hash key `anamnesis:redact_seq:{session_id}`
# ARGV[1] = hmac_digest, ARGV[2] = category, ARGV[3] = ttl_seconds
ASSIGN_PLACEHOLDER_LUA = """
local existing = redis.call('HGET', KEYS[1], ARGV[1])
if existing then
    return existing
end
local idx = redis.call('HINCRBY', KEYS[2], ARGV[2], 1)
local tag = '<' .. ARGV[2] .. '_' .. tostring(idx) .. '>'
redis.call('HSET', KEYS[1], ARGV[1], tag)
local ttl = tonumber(ARGV[3])
redis.call('EXPIRE', KEYS[1], ttl)
redis.call('EXPIRE', KEYS[2], ttl)
return tag
"""

# Clinical, anatomical, and Roman-Urdu words that must NEVER be mistaken for a person's name
_CLINICAL_NON_NAMES: frozenset[str] = frozenset(
    {
        "pain",
        "ache",
        "knee",
        "shoulder",
        "back",
        "neck",
        "ankle",
        "wrist",
        "hip",
        "leg",
        "arm",
        "right",
        "left",
        "nahi",
        "nahin",
        "haan",
        "ji",
        "dard",
        "sujan",
        "chakkar",
        "kamar",
        "ghutna",
        "gardan",
        "kandha",
        "sunn",
        "kamzori",
        "bas",
        "sirf",
        "lekin",
        "magar",
        "medicare",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "parkinson",
        "achilles",
        "meniscus",
        "sciatica",
        "arthritis",
        "diabetes",
        "therex",
        "ultrasound",
    }
)

_STRUCTURED_PHI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CNIC", re.compile(r"\b\d{5}-\d{7}-\d\b|\b\d{13}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "MRN",
        re.compile(
            r"\b(?:MRN|medical\s+record(?:\s+number)?|patient\s+id)\s*[:#-]?\s*[A-Za-z0-9-]{4,16}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?:\+92[-\s]?3\d{2}[-\s]?\d{7}\b|\b03\d{2}[-\s]?\d{7}\b"
            r"|(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b)"
        ),
    ),
    (
        "DOB",
        re.compile(
            r"\b(?:DOB|date\s+of\s+birth|born\s+on)\s*[:#-]?\s*"
            r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})\b",
            re.IGNORECASE,
        ),
    ),
)

# Contextual person-name introductions capturing ONLY the name group (group 1)
_NAME_CONTEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:Mr|Mrs|Ms|Miss|Dr|Prof)\.?\s+([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\b"),
    re.compile(
        r"\b(?:my\s+name\s+is|this\s+is\s+patient|patient\s+named|"
        r"mera\s+naam)\s+([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?i:hi|hello|welcome|salam|assalam[- ]o[- ]alaikum),?\s+"
        r"([A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?)\b"
    ),
)


@dataclass(frozen=True, slots=True)
class DetectedPhiSpan:
    """Character-offset PII/PHI span prior to HMAC placeholder substitution."""

    char_start: int
    char_end: int
    category: str
    surface: str


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """Redacted text and count of replaced PHI spans."""

    redacted_text: str
    redacted_count: int


class RedactRedisProtocol(Protocol):
    async def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...


class InMemoryPlaceholderMapper:
    """Zero-I/O session-consistent HMAC placeholder mapper for fast unit & CPU passes."""

    def __init__(self) -> None:
        self._tags_by_session: dict[str, dict[str, str]] = {}
        self._counts_by_session: dict[str, dict[str, int]] = {}

    def resolve_sync(self, session_key: str, hmac_digest: str, category: str) -> str:
        session_tags = self._tags_by_session.setdefault(session_key, {})
        if hmac_digest in session_tags:
            return session_tags[hmac_digest]
        session_counts = self._counts_by_session.setdefault(session_key, {})
        idx = session_counts.get(category, 0) + 1
        session_counts[category] = idx
        tag = f"<{category}_{idx}>"
        session_tags[hmac_digest] = tag
        return tag

    def snapshot_digests(self, session_key: str) -> dict[str, str]:
        """Return `{hmac_digest: placeholder}` so tests can prove zero raw PHI is stored."""
        return dict(self._tags_by_session.get(session_key, {}))


def compute_phi_hmac(session_dek: bytes, category: str, surface: str) -> str:
    """Compute keyed HMAC-SHA256 digest of normalized PHI surface text."""
    normalized = re.sub(r"\s+", " ", surface.strip().lower())
    normalized = re.sub(r"[^\w@+]", "", normalized)
    msg = f"{category}:{normalized}".encode()
    return hmac.new(session_dek, msg, hashlib.sha256).hexdigest()[:32]


def _is_valid_person_candidate(candidate: str) -> bool:
    tokens = [t.lower() for t in candidate.split() if t]
    if not tokens:
        return False
    return not any(t in _CLINICAL_NON_NAMES for t in tokens)


def detect_phi_spans(text: str, presidio_engine: Any | None = None) -> list[DetectedPhiSpan]:
    """Detect non-overlapping PII/PHI spans (longest span wins on overlap)."""
    candidates: list[DetectedPhiSpan] = []

    for category, pattern in _STRUCTURED_PHI_PATTERNS:
        for match in pattern.finditer(text):
            candidates.append(
                DetectedPhiSpan(
                    char_start=match.start(),
                    char_end=match.end(),
                    category=category,
                    surface=match.group(0),
                )
            )

    for name_pat in _NAME_CONTEXT_PATTERNS:
        for match in name_pat.finditer(text):
            name_val = match.group(1)
            if _is_valid_person_candidate(name_val):
                candidates.append(
                    DetectedPhiSpan(
                        char_start=match.start(1),
                        char_end=match.end(1),
                        category="PERSON",
                        surface=name_val,
                    )
                )

    if presidio_engine is not None:
        presidio_results = presidio_engine.analyze(
            text=text,
            language="en",
            entities=["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN"],
        )
        cat_map = {
            "PERSON": "PERSON",
            "PHONE_NUMBER": "PHONE",
            "EMAIL_ADDRESS": "EMAIL",
            "US_SSN": "SSN",
        }
        for res in presidio_results:
            surf = text[res.start : res.end]
            mapped_cat = cat_map.get(res.entity_type, "PHI")
            if mapped_cat == "PERSON" and not _is_valid_person_candidate(surf):
                continue
            candidates.append(
                DetectedPhiSpan(
                    char_start=int(res.start),
                    char_end=int(res.end),
                    category=mapped_cat,
                    surface=surf,
                )
            )

    # Deduplicate & resolve overlaps: longest span wins, earliest start breaks ties
    candidates.sort(key=lambda s: (-(s.char_end - s.char_start), s.char_start))
    accepted: list[DetectedPhiSpan] = []
    for cand in candidates:
        if any(
            not (cand.char_end <= ex.char_start or cand.char_start >= ex.char_end)
            for ex in accepted
        ):
            continue
        accepted.append(cand)
    accepted.sort(key=lambda s: s.char_start)
    return accepted


class SessionPhiRedactor:
    """Session-consistent HMAC-SHA256 PHI redactor supporting sync CPU & async Redis."""

    def __init__(
        self,
        *,
        redis: RedactRedisProtocol | None = None,
        memory_mapper: InMemoryPlaceholderMapper | None = None,
        presidio_engine: Any | None = None,
        ttl_seconds: int = DEFAULT_REDACT_TTL_SECONDS,
    ) -> None:
        self._redis = redis
        self._memory = memory_mapper or InMemoryPlaceholderMapper()
        self._presidio = presidio_engine
        self._ttl_seconds = ttl_seconds

    @property
    def memory_mapper(self) -> InMemoryPlaceholderMapper:
        return self._memory

    def redact_sync(
        self,
        text: str,
        *,
        session_id: UUID,
        session_dek: bytes,
    ) -> RedactionResult:
        """Pure CPU synchronous redaction (safe inside `InferenceExecutor.run_cpu`)."""
        spans = detect_phi_spans(text, self._presidio)
        if not spans:
            return RedactionResult(redacted_text=text, redacted_count=0)

        skey = str(session_id)
        parts: list[str] = []
        cursor = 0
        for span in spans:
            parts.append(text[cursor : span.char_start])
            digest = compute_phi_hmac(session_dek, span.category, span.surface)
            tag = self._memory.resolve_sync(skey, digest, span.category)
            parts.append(tag)
            cursor = span.char_end
        parts.append(text[cursor:])
        return RedactionResult(redacted_text="".join(parts), redacted_count=len(spans))

    async def redact_async(
        self,
        text: str,
        *,
        session_id: UUID,
        session_dek: bytes,
    ) -> RedactionResult:
        """Async Redis-backed redaction persisting HMAC->tag mappings across shard moves."""
        if self._redis is None:
            return self.redact_sync(text, session_id=session_id, session_dek=session_dek)

        spans = detect_phi_spans(text, self._presidio)
        if not spans:
            return RedactionResult(redacted_text=text, redacted_count=0)

        hkey = f"anamnesis:redact:{session_id}"
        ckey = f"anamnesis:redact_seq:{session_id}"
        parts: list[str] = []
        cursor = 0
        for span in spans:
            parts.append(text[cursor : span.char_start])
            digest = compute_phi_hmac(session_dek, span.category, span.surface)
            raw_tag = await self._redis.eval(
                ASSIGN_PLACEHOLDER_LUA,
                2,
                hkey,
                ckey,
                digest,
                span.category,
                str(self._ttl_seconds),
            )
            tag = raw_tag.decode("utf-8") if isinstance(raw_tag, bytes) else str(raw_tag)
            parts.append(tag)
            cursor = span.char_end
        parts.append(text[cursor:])
        return RedactionResult(redacted_text="".join(parts), redacted_count=len(spans))

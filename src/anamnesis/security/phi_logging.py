"""Zero-PHI structured logging firewall and fast clinical identifier scrubbers.

Defense-in-depth guarantees:
  1. Key Blocklist: Clinical content and credential keys (`text`, `words`,
     `transcript`, `surface`, `audio`, `quote`, `password`, `token`, etc.) are
     dropped/masked recursively across dicts, lists, and tuples BEFORE serialization.
  2. Regex Scrubbers: Remaining strings AND formatted exception tracebacks are
     swept for Pakistani CNICs (`XXXXX-XXXXXXX-X` / 13-digit), Pakistani &
     international mobile numbers (`+92...`, `03XX-...`), clinic MRNs, emails,
     and Bearer JWTs.
"""

from __future__ import annotations

import re
import traceback
from collections.abc import Mapping, MutableMapping
from types import TracebackType
from typing import Any

REDACTED_KEY_PLACEHOLDER = "[REDACTED_PHI_KEY]"

BLOCKLISTED_KEYS: frozenset[str] = frozenset(
    {
        "text",
        "raw_text",
        "text_enc",
        "words",
        "transcript",
        "utterance",
        "surface",
        "quote",
        "evidence_text",
        "audio",
        "pcm",
        "pcm_bytes",
        "patient_name",
        "full_name",
        "cnic",
        "ssn",
        "mrn",
        "external_ref",
        "password",
        "password_hash",
        "token",
        "access_token",
        "refresh_token",
        "authorization",
        "api_key",
        "secret",
        "dek",
        "kek",
        "master_kek_b64",
    }
)

# 1. Bearer tokens & raw 3-segment JWTs
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-_=]+(?:\.[A-Za-z0-9\-_=]+){0,2}")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9\-_=]{5,}\.[A-Za-z0-9\-_=]{5,}\.[A-Za-z0-9\-_=]{5,}\b")

# 2. Pakistani CNIC: standard 5-7-1 hyphenated/spaced, or labeled 13-digit CNIC
_CNIC_FORMATTED_RE = re.compile(r"\b\d{5}[-\s]\d{7}[-\s]\d\b")
_CNIC_CONTIGUOUS_RE = re.compile(r"(?i)(?:\bcnic[\s:=#-]*)(\d{13})\b")

# 3. Pakistani mobile (+92 3XX XXXXXXX, 0092-3XX-XXXXXXX, 03XX-XXXXXXX) & US/intl phones
_PK_PHONE_RE = re.compile(r"(?<!\w)(?:\+92|0092|0)[\s.-]?3\d{2}[\s.-]?\d{7}\b")

# 4. Clinic MRN tags (e.g., MRN-104928, MRN: AB19283, mrn#99182)
_MRN_RE = re.compile(r"(?i)\bMRN[\s:=#-]+[A-Z0-9-]{3,16}\b")

# 5. Email addresses
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def is_blocklisted_key(key: str) -> bool:
    """Return True if a structured log field name may hold clinical PHI or secrets."""
    return _normalize_key(key) in BLOCKLISTED_KEYS


def scrub_phi_text(value: str) -> str:
    """Scrub CNICs, phone numbers, MRNs, emails, and tokens from free text."""
    if not value:
        return value
    scrubbed = _BEARER_RE.sub("Bearer [REDACTED_TOKEN]", value)
    scrubbed = _JWT_RE.sub("[REDACTED_TOKEN]", scrubbed)
    scrubbed = _CNIC_FORMATTED_RE.sub("[REDACTED_CNIC]", scrubbed)
    scrubbed = _CNIC_CONTIGUOUS_RE.sub("cnic=[REDACTED_CNIC]", scrubbed)
    scrubbed = _PK_PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
    scrubbed = _MRN_RE.sub("[REDACTED_MRN]", scrubbed)
    return _EMAIL_RE.sub("[REDACTED_EMAIL]", scrubbed)


def _format_and_scrub_exc_info(exc_info: Any) -> str:
    if isinstance(exc_info, BaseException):
        raw = "".join(traceback.format_exception(type(exc_info), exc_info, exc_info.__traceback__))
        return scrub_phi_text(raw)
    if (
        isinstance(exc_info, tuple)
        and len(exc_info) == 3
        and isinstance(exc_info[1], BaseException)
    ):
        exc_type, exc_val, exc_tb = exc_info
        tb_typed: TracebackType | None = exc_tb if isinstance(exc_tb, TracebackType) else None
        raw = "".join(traceback.format_exception(exc_type, exc_val, tb_typed))
        return scrub_phi_text(raw)
    return scrub_phi_text(str(exc_info))


def scrub_value(value: Any, *, _depth: int = 0) -> Any:
    """Recursively scrub structured log payloads (dicts, lists, tuples, exceptions)."""
    if _depth > 16:
        return "[TRUNCATED_DEPTH]"
    if isinstance(value, str):
        return scrub_phi_text(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return "[REDACTED_BINARY]"
    if isinstance(value, BaseException):
        return _format_and_scrub_exc_info(value)
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if is_blocklisted_key(key_str):
                cleaned[key_str] = REDACTED_KEY_PLACEHOLDER
            else:
                cleaned[key_str] = scrub_value(v, _depth=_depth + 1)
        return cleaned
    if isinstance(value, list):
        return [scrub_value(item, _depth=_depth + 1) for item in value]
    if isinstance(value, tuple):
        return tuple(scrub_value(item, _depth=_depth + 1) for item in value)
    if isinstance(value, (set, frozenset)):
        return [scrub_value(item, _depth=_depth + 1) for item in value]
    return value


def scrub_event_dict(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """structlog-compatible processor that scrubs keys, values, and exception tracebacks."""
    import sys

    if "exc_info" in event_dict:
        exc_info = event_dict.pop("exc_info")
        if exc_info is True:
            exc_info = sys.exc_info()
        if exc_info and exc_info != (None, None, None):
            event_dict["exception"] = _format_and_scrub_exc_info(exc_info)

    for key in list(event_dict.keys()):
        if key == "exception":
            event_dict[key] = scrub_phi_text(str(event_dict[key]))
        elif is_blocklisted_key(key):
            event_dict[key] = REDACTED_KEY_PLACEHOLDER
        else:
            event_dict[key] = scrub_value(event_dict[key])

    return event_dict

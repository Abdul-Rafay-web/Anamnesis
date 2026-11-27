"""RFC 9562 UUID version 7 generator with sub-millisecond monotonicity.

Layout (128 bits total, big-endian):
  - Bits   0..47 (48 bits): unix_ts_ms (unsigned Unix epoch milliseconds)
  - Bits  48..51 ( 4 bits): ver = 0b0111 (7)
  - Bits  52..63 (12 bits): rand_a (monotonic counter seeded per-ms via CSPRNG)
  - Bits  64..65 ( 2 bits): var = 0b10 (RFC 9562 variant)
  - Bits  66..127(62 bits): rand_b (cryptographic random entropy via os.urandom)

Why UUIDv7 matters in PostgreSQL:
  Random UUIDv4 scatters inserts across every page of a B-tree index, causing
  random disk I/O, WAL write amplification, and ~55% leaf-page density.
  UUIDv7's 48-bit millisecond prefix makes primary-key inserts strictly append-only
  at the right edge of the B-tree (~95% leaf-page density) while remaining globally
  unique without database round-trips.
"""

from __future__ import annotations

import os
import threading
import time
from uuid import UUID

_MAX_48BIT_MS = (1 << 48) - 1
_MASK_12BIT = 0x0FFF
_MASK_62BIT = (1 << 62) - 1
_SEED_11BIT_MASK = 0x07FF  # Leaves >= 2,048 monotonic steps inside the same ms

_lock = threading.Lock()
_last_ms: int = -1
_last_seq: int = 0


def _build_uuid7_int(unix_ms: int, rand_a: int, rand_b: int) -> int:
    if not (0 <= unix_ms <= _MAX_48BIT_MS):
        msg = f"unix_ms out of 48-bit unsigned range: {unix_ms}"
        raise ValueError(msg)
    return (
        ((unix_ms & _MAX_48BIT_MS) << 80)
        | (0x7 << 76)
        | ((rand_a & _MASK_12BIT) << 64)
        | (0b10 << 62)
        | (rand_b & _MASK_62BIT)
    )


def new_id() -> UUID:
    """Generate a thread-safe, strictly monotonic RFC 9562 UUIDv7."""
    global _last_ms, _last_seq

    entropy = os.urandom(10)
    rand_b = int.from_bytes(entropy[2:], "big") & _MASK_62BIT

    with _lock:
        now_ms = time.time_ns() // 1_000_000
        if now_ms > _last_ms:
            _last_ms = now_ms
            _last_seq = int.from_bytes(entropy[:2], "big") & _SEED_11BIT_MASK
        else:
            # Same millisecond OR minor backward NTP clock slew: advance sequence
            _last_seq += 1
            if _last_seq > _MASK_12BIT:
                # Sequence overflow (>4,096 IDs in 1 ms): borrow next millisecond
                _last_ms += 1
                _last_seq = int.from_bytes(entropy[:2], "big") & _SEED_11BIT_MASK
        ts_ms = _last_ms
        seq = _last_seq

    return UUID(int=_build_uuid7_int(ts_ms, seq, rand_b))


def uuid7_from_ms(unix_ms: int) -> UUID:
    """Construct a deterministic-timestamp UUIDv7 for tests and replay fixtures."""
    entropy = os.urandom(10)
    rand_a = int.from_bytes(entropy[:2], "big") & _MASK_12BIT
    rand_b = int.from_bytes(entropy[2:], "big") & _MASK_62BIT
    return UUID(int=_build_uuid7_int(unix_ms, rand_a, rand_b))


def extract_unix_ms(value: UUID) -> int:
    """Extract the 48-bit Unix epoch millisecond timestamp from a UUIDv7."""
    if not is_uuid7(value):
        msg = f"Expected UUIDv7 (version=7, RFC 9562 variant), got {value}"
        raise ValueError(msg)
    return (value.int >> 80) & _MAX_48BIT_MS


def is_uuid7(value: UUID) -> bool:
    """Return True if value conforms to RFC 9562 UUID version 7."""
    version = (value.int >> 76) & 0xF
    variant = (value.int >> 62) & 0b11
    return version == 7 and variant == 0b10

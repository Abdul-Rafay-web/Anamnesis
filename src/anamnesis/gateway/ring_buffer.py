"""Drift-free byte-counted monotonic session clock and circular 10s PCM16 ring buffer.

Why byte-counting beats wall clocks (`time.time()`):
  1. NTP syncs can slew or step `time.time()` backward mid-visit.
  2. Network jitter makes packet arrival timestamps uneven (e.g., three 100 ms frames
     arriving in a 5 ms TCP burst after a Wi-Fi hiccup).
  3. Raw 16 kHz mono 16-bit PCM has an exact physical law:
       16,000 samples/sec * 2 bytes/sample = 32,000 bytes/sec = 32 bytes/ms.
     Counting total PCM bytes (`total_bytes * 1000 // 32000`) gives an exact,
     deterministic, monotonic audio timeline with zero drift and zero sub-ms loss.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from anamnesis.domain.errors import ValidationError

SAMPLE_RATE_HZ = 16_000
BYTES_PER_SAMPLE = 2
BYTES_PER_SECOND = SAMPLE_RATE_HZ * BYTES_PER_SAMPLE  # 32,000 bytes/s
BYTES_PER_MS = BYTES_PER_SECOND // 1_000  # 32 bytes/ms
STANDARD_FRAME_MS = 100
STANDARD_FRAME_BYTES = BYTES_PER_MS * STANDARD_FRAME_MS  # 3,200 bytes


@dataclass(frozen=True, slots=True)
class AudioFrame:
    """Immutable slice of 16 kHz mono int16 PCM stamped on the monotonic session clock."""

    start_ms: int
    end_ms: int
    payload: bytes


class MonotonicAudioClock:
    """Exact byte-counted monotonic session audio clock."""

    __slots__ = ("_total_bytes",)

    def __init__(self, *, initial_bytes: int = 0) -> None:
        if initial_bytes < 0 or initial_bytes % BYTES_PER_SAMPLE != 0:
            msg = f"initial_bytes must be a non-negative multiple of {BYTES_PER_SAMPLE}"
            raise ValidationError(msg)
        self._total_bytes = initial_bytes

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def current_ms(self) -> int:
        return (self._total_bytes * 1_000) // BYTES_PER_SECOND

    def advance(self, byte_length: int) -> tuple[int, int]:
        """Advance clock by `byte_length` PCM bytes and return `(start_ms, end_ms)`."""
        if byte_length <= 0 or byte_length % BYTES_PER_SAMPLE != 0:
            msg = f"PCM16 frame length must be a positive even integer, got {byte_length}"
            raise ValidationError(msg)
        start_ms = self.current_ms
        self._total_bytes += byte_length
        end_ms = self.current_ms
        return start_ms, end_ms


class AudioRingBuffer:
    """Bounded circular buffer retaining the trailing N seconds of PCM16 frames for replay."""

    __slots__ = ("_buffered_bytes", "_clock", "_frames", "_max_bytes")

    def __init__(
        self,
        *,
        capacity_seconds: int = 10,
        clock: MonotonicAudioClock | None = None,
    ) -> None:
        if capacity_seconds <= 0:
            msg = "Ring buffer capacity_seconds must be positive"
            raise ValidationError(msg)
        self._max_bytes = capacity_seconds * BYTES_PER_SECOND
        self._clock = clock if clock is not None else MonotonicAudioClock()
        self._frames: deque[AudioFrame] = deque()
        self._buffered_bytes = 0

    @property
    def clock(self) -> MonotonicAudioClock:
        return self._clock

    @property
    def current_ms(self) -> int:
        return self._clock.current_ms

    @property
    def buffered_bytes(self) -> int:
        return self._buffered_bytes

    @property
    def oldest_ms(self) -> int:
        return self._frames[0].start_ms if self._frames else self._clock.current_ms

    def append(self, payload: bytes) -> AudioFrame:
        """Stamp `payload` on the monotonic clock, append it, and evict frames older than cap."""
        start_ms, end_ms = self._clock.advance(len(payload))
        frame = AudioFrame(start_ms=start_ms, end_ms=end_ms, payload=payload)
        self._frames.append(frame)
        self._buffered_bytes += len(payload)

        while self._buffered_bytes > self._max_bytes and len(self._frames) > 1:
            evicted = self._frames.popleft()
            self._buffered_bytes -= len(evicted.payload)
        return frame

    def slice_from(self, from_ms: int) -> list[AudioFrame]:
        """Return ordered frames whose `end_ms > from_ms`, trimming any partial leading frame."""
        replayed: list[AudioFrame] = []
        for frame in self._frames:
            if frame.end_ms <= from_ms:
                continue
            if frame.start_ms < from_ms < frame.end_ms:
                # Trim exact leading milliseconds so replay begins cleanly at `from_ms`
                skip_ms = from_ms - frame.start_ms
                skip_bytes = skip_ms * BYTES_PER_MS
                if 0 < skip_bytes < len(frame.payload):
                    replayed.append(
                        AudioFrame(
                            start_ms=from_ms,
                            end_ms=frame.end_ms,
                            payload=frame.payload[skip_bytes:],
                        )
                    )
                    continue
            replayed.append(frame)
        return replayed

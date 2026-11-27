"""Unit tests for 31-tap anti-aliasing FIR filter math, monotonic clock, and ring buffer."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from anamnesis.domain.errors import ValidationError
from anamnesis.domain.ids import new_id
from anamnesis.gateway.fallback_sink import EncryptedAudioFallbackSink, InMemoryObjectStorage
from anamnesis.gateway.ring_buffer import (
    BYTES_PER_MS,
    STANDARD_FRAME_BYTES,
    AudioRingBuffer,
    MonotonicAudioClock,
)
from anamnesis.security.crypto import generate_dek


def _build_hamming_31_coeffs(
    num_taps: int = 31,
    cutoff_hz: float = 7_200.0,
    sample_rate_hz: float = 48_000.0,
) -> list[float]:
    """Reference Python mirror of `web/src/audio/fir_coeffs.ts`."""
    center = (num_taps - 1) / 2.0
    fc = cutoff_hz / sample_rate_hz
    raw: list[float] = []
    for n in range(num_taps):
        k = n - center
        sinc = 2.0 * fc if k == 0 else math.sin(2.0 * math.pi * fc * k) / (math.pi * k)
        hamming = 0.54 - 0.46 * math.cos(2.0 * math.pi * n / (num_taps - 1))
        raw.append(sinc * hamming)
    s = sum(raw)
    return [x / s for x in raw]


def _freq_response_db(coeffs: list[float], freq_hz: float, fs_hz: float = 48_000.0) -> float:
    omega = 2.0 * math.pi * freq_hz / fs_hz
    re = sum(h * math.cos(omega * n) for n, h in enumerate(coeffs))
    im = -sum(h * math.sin(omega * n) for n, h in enumerate(coeffs))
    mag = math.hypot(re, im)
    return 20.0 * math.log10(max(mag, 1e-12))


def test_fir_31_tap_anti_aliasing_passband_and_stopband_attenuation() -> None:
    worklet_ts = Path("web/src/audio/pcm16_worklet.ts")
    coeffs_ts = Path("web/src/audio/fir_coeffs.ts")
    assert worklet_ts.exists() and coeffs_ts.exists()

    h = _build_hamming_31_coeffs()
    assert len(h) == 31
    # Linear-phase symmetry: h[n] == h[30 - n]
    for i in range(15):
        assert math.isclose(h[i], h[30 - i], rel_tol=1e-12)
    # Unity DC gain
    assert math.isclose(sum(h), 1.0, rel_tol=1e-12)
    # Passband speech fundamental & formants (300 Hz, 1 kHz, 4 kHz) preserved within 0.1 dB
    for speech_hz in (300.0, 1_000.0, 4_000.0):
        assert abs(_freq_response_db(h, speech_hz)) < 0.1
    # High-pitched noise at 12 kHz (which would alias to 4 kHz without FIR!) attenuated > 40 dB
    assert _freq_response_db(h, 12_000.0) < -40.0


def test_monotonic_audio_clock_exact_byte_counting() -> None:
    clock = MonotonicAudioClock()
    assert clock.current_ms == 0

    for idx in range(10):
        start_ms, end_ms = clock.advance(STANDARD_FRAME_BYTES)
        assert start_ms == idx * 100
        assert end_ms == (idx + 1) * 100

    assert clock.current_ms == 1_000
    with pytest.raises(ValidationError):
        clock.advance(3)  # Odd byte count cannot represent int16 samples


def test_ring_buffer_retains_trailing_window_and_trims_partial_leading_frame() -> None:
    ring = AudioRingBuffer(capacity_seconds=1)  # 1,000 ms = 32,000 bytes
    for i in range(15):  # 1,500 ms total -> oldest 500 ms evicted
        ring.append(bytes([i]) * STANDARD_FRAME_BYTES)

    assert ring.current_ms == 1_500
    assert ring.oldest_ms == 500

    # Slice from mid-frame watermark 750 ms -> first replayed frame trimmed to 750..800 ms!
    sliced = ring.slice_from(750)
    assert sliced[0].start_ms == 750
    assert sliced[0].end_ms == 800
    assert len(sliced[0].payload) == 50 * BYTES_PER_MS
    assert sliced[-1].end_ms == 1_500


async def test_encrypted_audio_fallback_sink_roundtrip_and_aad_integrity() -> None:
    storage = InMemoryObjectStorage()
    session_id = new_id()
    dek = generate_dek()
    sink = EncryptedAudioFallbackSink(
        storage=storage,
        session_id=session_id,
        session_dek=dek,
    )
    ring = AudioRingBuffer(capacity_seconds=2)
    frame = ring.append(b"\x12\x34" * 1600)

    entry = await sink.write_frame(frame)
    recovered = await sink.read_frame(entry)
    assert recovered == frame

    # Tampering with start_ms metadata must fail AES-GCM AAD verification
    wrong_sink = EncryptedAudioFallbackSink(
        storage=storage,
        session_id=new_id(),
        session_dek=dek,
    )
    from cryptography.exceptions import InvalidTag

    with pytest.raises(InvalidTag):
        await wrong_sink.read_frame(entry)

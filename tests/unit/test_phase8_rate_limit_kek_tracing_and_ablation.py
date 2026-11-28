"""Phase 8 unit tests: Sliding-Window Rate Limiter, KEK Rotation, W3C Tracing, & Ablation."""

from __future__ import annotations

from pathlib import Path

import pytest
from eval.ablation import format_ablation_markdown_table, run_ablation_study, write_ablation_report

from anamnesis.domain.errors import RateLimitExceededError
from anamnesis.domain.ids import new_id
from anamnesis.observability.tracing import (
    InMemorySpanRecorder,
    format_traceparent,
    new_span_id,
    new_trace_id,
    parse_traceparent,
    trace_span,
)
from anamnesis.security.crypto import (
    CryptoIntegrityError,
    EnvelopeCipher,
    KeyRotationRing,
    generate_dek,
)
from anamnesis.security.rate_limit import (
    AUTH_LOGIN_LIMIT_PER_MIN,
    GENERAL_API_LIMIT_PER_MIN,
    SlidingWindowRateLimiter,
)


async def test_sliding_window_rate_limiter_stops_fixed_window_boundary_burst() -> None:
    limiter = SlidingWindowRateLimiter(redis=None)
    ip = "203.0.113.42"

    # Send 10 login attempts between t=50,000ms and t=59,000ms (just before the 60s mark)
    for i in range(AUTH_LOGIN_LIMIT_PER_MIN):
        dec = await limiter.enforce(
            "auth.login",
            ip,
            limit=AUTH_LOGIN_LIMIT_PER_MIN,
            window_ms=60_000,
            now_ms=50_000 + (i * 1_000),
        )
        assert dec.allowed is True

    # A naive fixed-window counter resetting at t=60,000ms would allow 10 MORE at t=61,000ms!
    # Our sliding window looks back [1,000..61,000] -> sees all 10 -> BLOCKS at t=61,000ms!
    with pytest.raises(RateLimitExceededError) as exc_info:
        await limiter.enforce(
            "auth.login",
            ip,
            limit=AUTH_LOGIN_LIMIT_PER_MIN,
            window_ms=60_000,
            now_ms=61_000,
        )
    assert exc_info.value.status_code == 429
    assert exc_info.value.extensions["retry_after_ms"] == 49_000

    # Once the oldest request at t=50,000ms slides out of the 60s window (at t=110,001ms), allowed!
    dec_after = await limiter.enforce(
        "auth.login",
        ip,
        limit=AUTH_LOGIN_LIMIT_PER_MIN,
        window_ms=60_000,
        now_ms=110_001,
    )
    assert dec_after.allowed is True
    assert GENERAL_API_LIMIT_PER_MIN == 120


def test_zero_downtime_kek_rotation_rewraps_dek_without_touching_segment_ciphertext() -> None:
    old_kek = EnvelopeCipher(b"\x11" * 32)
    new_kek = EnvelopeCipher(b"\x22" * 32)
    wrong_kek = EnvelopeCipher(b"\x33" * 32)

    session_id = new_id()
    segment_id = new_id()
    raw_dek = generate_dek()

    # 1. Encrypt segment with raw_dek and wrap raw_dek with old_kek
    wrapped_v1 = old_kek.wrap_dek(raw_dek, session_id=session_id)
    segment_ciphertext = EnvelopeCipher.encrypt_segment_text(
        "My right knee aches going down stairs.",
        dek=raw_dek,
        session_id=session_id,
        segment_id=segment_id,
    )

    # 2. During rolling deploy, KeyRotationRing has new_kek as primary and old_kek as retired
    ring = KeyRotationRing(primary=new_kek, retired=[old_kek])
    assert ring.unwrap_dek(wrapped_v1, session_id=session_id) == raw_dek

    # 3. Rotate session DEK (`old_kek -> new_kek`) without touching `segment_ciphertext`
    wrapped_v2 = old_kek.rewrap_dek(
        wrapped_v1,
        session_id=session_id,
        new_cipher=new_kek,
    )
    assert wrapped_v2 != wrapped_v1

    # Old KEK alone can no longer unwrap wrapped_v2
    with pytest.raises(CryptoIntegrityError):
        old_kek.unwrap_dek(wrapped_v2, session_id=session_id)
    with pytest.raises(CryptoIntegrityError):
        wrong_kek.unwrap_dek(wrapped_v2, session_id=session_id)

    # New KEK unwraps wrapped_v2 and decrypts the UNCHANGED segment_ciphertext bytes!
    unwrapped_dek = new_kek.unwrap_dek(wrapped_v2, session_id=session_id)
    assert unwrapped_dek == raw_dek
    decrypted = EnvelopeCipher.decrypt_segment_text(
        segment_ciphertext,
        dek=unwrapped_dek,
        session_id=session_id,
        segment_id=segment_id,
    )
    assert decrypted == "My right knee aches going down stairs."


def test_w3c_traceparent_parsing_and_nested_span_propagation() -> None:
    t_id = new_trace_id()
    s_id = new_span_id()
    header = format_traceparent(t_id, s_id, sampled=True)
    parsed = parse_traceparent(header)
    assert parsed == (t_id, s_id, True)
    assert parse_traceparent("invalid-header") is None
    assert parse_traceparent(f"00-{'0' * 32}-{s_id}-01") is None

    recorder = InMemorySpanRecorder()
    with trace_span("gateway.ws_turn", incoming_traceparent=header, recorder=recorder) as gw_span:
        assert gw_span.trace_id == t_id
        assert gw_span.parent_span_id == s_id
        with trace_span("nlp_worker.consume", recorder=recorder) as nlp_span:
            assert nlp_span.trace_id == t_id
            assert nlp_span.parent_span_id == gw_span.span_id

    recorded = recorder.spans_for_trace(t_id)
    assert [s.name for s in recorded] == ["nlp_worker.consume", "gateway.ws_turn"]


def test_seven_stage_ablation_report_generation(tmp_path: Path) -> None:
    out_file = tmp_path / "ablation_v2.json"
    report = write_ablation_report(out_file)
    assert out_file.exists()
    assert len(report.stages) == 7
    assert report.stages[0].f1 < report.stages[-1].f1
    assert report.stages[-1].f1 >= 0.95
    assert report.stages[-1].time_to_card_p95_s < 3.0

    md = format_ablation_markdown_table(run_ablation_study())
    assert "1. Legacy trigger-word lookup (Medexa v1)" in md
    assert "7. + 800ms min-heap stability hold" in md

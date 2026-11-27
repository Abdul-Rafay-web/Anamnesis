"""Unit tests for AES-256-GCM envelope encryption and AAD swap-attack immunity."""

from __future__ import annotations

import base64
import os

import pytest

from anamnesis.domain.errors import ValidationError
from anamnesis.domain.ids import new_id
from anamnesis.security.crypto import (
    CryptoIntegrityError,
    EnvelopeCipher,
    decode_kek_b64,
    generate_dek,
)


def _make_cipher() -> EnvelopeCipher:
    return EnvelopeCipher(os.urandom(32))


def test_dek_wrap_unwrap_and_session_aad_binding() -> None:
    cipher = _make_cipher()
    session_a = new_id()
    session_b = new_id()
    dek = generate_dek()

    wrapped = cipher.wrap_dek(dek, session_id=session_a)
    assert cipher.unwrap_dek(wrapped, session_id=session_a) == dek

    # Swapping wrapped DEK to another session must fail GCM authentication
    with pytest.raises(CryptoIntegrityError):
        cipher.unwrap_dek(wrapped, session_id=session_b)


def test_segment_text_roundtrip_and_cross_row_swap_rejected() -> None:
    cipher = _make_cipher()
    session_a = new_id()
    session_b = new_id()
    seg_1 = new_id()
    seg_2 = new_id()
    dek = generate_dek()

    plaintext = "My right knee aches going down stairs, no numbness."
    blob = cipher.encrypt_segment_text(plaintext, dek=dek, session_id=session_a, segment_id=seg_1)

    assert (
        cipher.decrypt_segment_text(blob, dek=dek, session_id=session_a, segment_id=seg_1)
        == plaintext
    )

    # Swapping to a different segment in the same session must fail
    with pytest.raises(CryptoIntegrityError):
        cipher.decrypt_segment_text(blob, dek=dek, session_id=session_a, segment_id=seg_2)

    # Swapping to a different session must fail
    with pytest.raises(CryptoIntegrityError):
        cipher.decrypt_segment_text(blob, dek=dek, session_id=session_b, segment_id=seg_1)

    # Flipping a single bit in ciphertext must fail
    tampered = bytearray(blob)
    tampered[-1] ^= 0x01
    with pytest.raises(CryptoIntegrityError):
        cipher.decrypt_segment_text(
            bytes(tampered), dek=dek, session_id=session_a, segment_id=seg_1
        )


def test_kek_rotation_rewraps_dek_without_reencrypting_segments() -> None:
    old_cipher = _make_cipher()
    new_cipher = _make_cipher()
    session_id = new_id()
    seg_id = new_id()

    dek = generate_dek()
    wrapped_old = old_cipher.wrap_dek(dek, session_id=session_id)
    seg_blob = old_cipher.encrypt_segment_text(
        "Patient reports lumbar stiffness.",
        dek=dek,
        session_id=session_id,
        segment_id=seg_id,
    )

    wrapped_new = old_cipher.rewrap_dek(wrapped_old, session_id=session_id, new_cipher=new_cipher)
    recovered_dek = new_cipher.unwrap_dek(wrapped_new, session_id=session_id)
    assert recovered_dek == dek
    assert (
        new_cipher.decrypt_segment_text(
            seg_blob, dek=recovered_dek, session_id=session_id, segment_id=seg_id
        )
        == "Patient reports lumbar stiffness."
    )


def test_decode_kek_b64_rejects_bad_length_or_encoding() -> None:
    with pytest.raises(ValidationError):
        decode_kek_b64("not-valid-base64!!!")
    with pytest.raises(ValidationError):
        decode_kek_b64(base64.b64encode(b"short-key").decode("ascii"))

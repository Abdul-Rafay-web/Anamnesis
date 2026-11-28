"""AES-256-GCM envelope encryption with AAD binding for zero-swap PHI protection.

Envelope Architecture:
  - Master Key Encryption Key (KEK): 256-bit key loaded from KMS / environment.
  - Per-Session Data Encryption Key (DEK): Fresh 256-bit CSPRNG key generated per
    clinical session, wrapped by the KEK using `session_id.bytes` as Associated
    Authenticated Data (AAD), and stored in `sessions.dek_wrapped`.
  - Transcript Segment Encryption: Each `segments.text_enc` is encrypted with the
    session DEK using `aad = session_id.bytes || segment_id.bytes`.

Why AAD matters:
  Without AAD, a compromised database account could copy `text_enc` from Patient A's
  segment into Patient B's row (a ciphertext-swapping / confused-deputy attack) and
  the application would decrypt it without error. Binding `(session_id || segment_id)`
  into the GCM authentication tag makes any cross-session or cross-segment swap
  cryptographically fail verification (`InvalidTag`).
"""

from __future__ import annotations

import base64
import os
from uuid import UUID

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from anamnesis.domain.errors import ValidationError

_AES_KEY_BYTES = 32
_GCM_NONCE_BYTES = 12
_GCM_TAG_BYTES = 16
_FORMAT_VERSION = b"\x01"
_MIN_BLOB_BYTES = len(_FORMAT_VERSION) + _GCM_NONCE_BYTES + _GCM_TAG_BYTES


class CryptoIntegrityError(Exception):
    """Raised when AES-256-GCM authentication fails (tampered or swapped ciphertext)."""


def decode_kek_b64(kek_b64: str) -> bytes:
    """Decode and validate a base64-encoded 256-bit Master KEK."""
    try:
        raw = base64.b64decode(kek_b64.encode("ascii"), validate=True)
    except Exception as exc:
        msg = "Master KEK must be valid base64"
        raise ValidationError(msg) from exc
    if len(raw) != _AES_KEY_BYTES:
        msg = f"Master KEK must decode to exactly {_AES_KEY_BYTES} bytes, got {len(raw)}"
        raise ValidationError(msg)
    return raw


def generate_dek() -> bytes:
    """Generate a cryptographically random 256-bit per-session DEK."""
    return os.urandom(_AES_KEY_BYTES)


def _seal(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    if len(key) != _AES_KEY_BYTES:
        msg = f"AES-256 key must be {_AES_KEY_BYTES} bytes, got {len(key)}"
        raise ValueError(msg)
    nonce = os.urandom(_GCM_NONCE_BYTES)
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)
    return _FORMAT_VERSION + nonce + ciphertext


def _open(key: bytes, blob: bytes, aad: bytes) -> bytes:
    if len(key) != _AES_KEY_BYTES:
        msg = f"AES-256 key must be {_AES_KEY_BYTES} bytes, got {len(key)}"
        raise ValueError(msg)
    if len(blob) < _MIN_BLOB_BYTES or blob[:1] != _FORMAT_VERSION:
        msg = "Malformed or unsupported ciphertext envelope"
        raise CryptoIntegrityError(msg)
    nonce = blob[1 : 1 + _GCM_NONCE_BYTES]
    ciphertext = blob[1 + _GCM_NONCE_BYTES :]
    try:
        return AESGCM(key).decrypt(nonce, ciphertext, aad)
    except InvalidTag as exc:
        msg = "AES-256-GCM authentication failed: ciphertext tampered or AAD mismatch"
        raise CryptoIntegrityError(msg) from exc


class EnvelopeCipher:
    """Stateless AES-256-GCM envelope cipher bound to a 256-bit Master KEK."""

    def __init__(self, master_kek: bytes) -> None:
        if len(master_kek) != _AES_KEY_BYTES:
            msg = f"Master KEK must be {_AES_KEY_BYTES} bytes, got {len(master_kek)}"
            raise ValidationError(msg)
        self._kek = master_kek

    @classmethod
    def from_base64(cls, kek_b64: str) -> EnvelopeCipher:
        """Construct an EnvelopeCipher from a base64-encoded 256-bit key."""
        return cls(decode_kek_b64(kek_b64))

    def wrap_dek(self, dek: bytes, *, session_id: UUID) -> bytes:
        """Wrap a per-session DEK with the Master KEK, bound to session_id via AAD."""
        return _seal(self._kek, dek, aad=b"dek:" + session_id.bytes)

    def unwrap_dek(self, wrapped_dek: bytes, *, session_id: UUID) -> bytes:
        """Unwrap a per-session DEK and verify it belongs to session_id."""
        dek = _open(self._kek, wrapped_dek, aad=b"dek:" + session_id.bytes)
        if len(dek) != _AES_KEY_BYTES:
            msg = "Unwrapped DEK has invalid length"
            raise CryptoIntegrityError(msg)
        return dek

    def rewrap_dek(
        self,
        wrapped_dek: bytes,
        *,
        session_id: UUID,
        new_cipher: EnvelopeCipher,
    ) -> bytes:
        """Rotate Master KEK by re-wrapping a session DEK without touching segment rows."""
        dek = self.unwrap_dek(wrapped_dek, session_id=session_id)
        return new_cipher.wrap_dek(dek, session_id=session_id)

    @staticmethod
    def encrypt_segment_text(
        plaintext: str,
        *,
        dek: bytes,
        session_id: UUID,
        segment_id: UUID,
    ) -> bytes:
        """Encrypt a transcript segment using the session DEK and (session_id || segment_id) AAD."""
        aad = session_id.bytes + segment_id.bytes
        return _seal(dek, plaintext.encode("utf-8"), aad=aad)

    @staticmethod
    def decrypt_segment_text(
        blob: bytes,
        *,
        dek: bytes,
        session_id: UUID,
        segment_id: UUID,
    ) -> str:
        """Decrypt a transcript segment and verify its (session_id || segment_id) AAD."""
        aad = session_id.bytes + segment_id.bytes
        raw = _open(dek, blob, aad=aad)
        return raw.decode("utf-8")


class KeyRotationRing:
    """Multi-KEK keyring supporting zero-downtime Master KEK rotation.

    Always wraps new DEKs with `primary`, while allowing `unwrap_dek` to fall back
    across `retired` KEKs until background DEK re-wrapping completes.
    """

    def __init__(
        self,
        primary: EnvelopeCipher,
        retired: tuple[EnvelopeCipher, ...] | list[EnvelopeCipher] = (),
    ) -> None:
        self._primary = primary
        self._retired = tuple(retired)

    @property
    def primary(self) -> EnvelopeCipher:
        return self._primary

    def wrap_dek(self, dek: bytes, *, session_id: UUID) -> bytes:
        return self._primary.wrap_dek(dek, session_id=session_id)

    def unwrap_dek(self, wrapped_dek: bytes, *, session_id: UUID) -> bytes:
        try:
            return self._primary.unwrap_dek(wrapped_dek, session_id=session_id)
        except CryptoIntegrityError:
            for old_cipher in self._retired:
                try:
                    return old_cipher.unwrap_dek(wrapped_dek, session_id=session_id)
                except CryptoIntegrityError:
                    continue
            raise

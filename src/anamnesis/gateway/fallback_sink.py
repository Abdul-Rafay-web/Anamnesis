"""Encrypted audio fallback sink for prolonged (>10s) upstream Deepgram outages.

When Deepgram cannot reconnect within 10 seconds, the gateway switches to degraded
audio buffering mode instead of dropping clinical speech: every PCM16 frame is sealed
with the session's AES-256-GCM DEK (`aad = b"audio:" || session_id || start_ms || end_ms`)
and persisted to an ObjectStorageBackend (local disk in dev / S3 or MinIO in prod)
for post-outage recovery.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from anamnesis.gateway.ring_buffer import AudioFrame

_FORMAT_VERSION = b"\x01"
_NONCE_BYTES = 12


@dataclass(frozen=True, slots=True)
class StoredEncryptedChunk:
    """Metadata of an encrypted fallback audio object."""

    key: str
    start_ms: int
    end_ms: int
    byte_length: int


class ObjectStorageBackend(Protocol):
    """Pluggable object storage interface (S3 / MinIO / local directory)."""

    async def put_object(self, key: str, data: bytes) -> None: ...
    async def get_object(self, key: str) -> bytes: ...


class InMemoryObjectStorage:
    """Deterministic in-memory object store for fast tests."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def put_object(self, key: str, data: bytes) -> None:
        self.objects[key] = data

    async def get_object(self, key: str) -> bytes:
        return self.objects[key]


class LocalDirectoryObjectStorage:
    """Filesystem-backed object storage for local development."""

    def __init__(self, root_dir: Path) -> None:
        self._root = root_dir

    async def put_object(self, key: str, data: bytes) -> None:
        target = (self._root / key).resolve()
        if not str(target).startswith(str(self._root.resolve())):
            msg = "Invalid object storage key path traversal"
            raise ValueError(msg)

        def _write() -> None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

        await asyncio.to_thread(_write)

    async def get_object(self, key: str) -> bytes:
        target = (self._root / key).resolve()
        if not str(target).startswith(str(self._root.resolve())):
            msg = "Invalid object storage key path traversal"
            raise ValueError(msg)
        return await asyncio.to_thread(target.read_bytes)


def _audio_aad(session_id: UUID, start_ms: int, end_ms: int) -> bytes:
    return (
        b"audio:"
        + session_id.bytes
        + start_ms.to_bytes(8, "big", signed=False)
        + end_ms.to_bytes(8, "big", signed=False)
    )


class EncryptedAudioFallbackSink:
    """Seals PCM16 audio frames with AES-256-GCM + AAD and writes to object storage."""

    def __init__(
        self,
        *,
        storage: ObjectStorageBackend,
        session_id: UUID,
        session_dek: bytes,
    ) -> None:
        if len(session_dek) != 32:
            msg = f"Session DEK must be 32 bytes, got {len(session_dek)}"
            raise ValueError(msg)
        self._storage = storage
        self._session_id = session_id
        self._aesgcm = AESGCM(session_dek)
        self._seq = 0
        self._manifest: list[StoredEncryptedChunk] = []

    @property
    def manifest(self) -> tuple[StoredEncryptedChunk, ...]:
        return tuple(self._manifest)

    async def write_frame(self, frame: AudioFrame) -> StoredEncryptedChunk:
        """Encrypt `frame.payload` with a deterministic-safe CSPRNG nonce and store it."""
        import os

        self._seq += 1
        nonce = os.urandom(_NONCE_BYTES)
        aad = _audio_aad(self._session_id, frame.start_ms, frame.end_ms)
        blob = _FORMAT_VERSION + nonce + self._aesgcm.encrypt(nonce, frame.payload, aad)
        key = (
            f"fallback-audio/{self._session_id}/{self._seq:08d}_{frame.start_ms}_{frame.end_ms}.enc"
        )
        await self._storage.put_object(key, blob)
        entry = StoredEncryptedChunk(
            key=key,
            start_ms=frame.start_ms,
            end_ms=frame.end_ms,
            byte_length=len(frame.payload),
        )
        self._manifest.append(entry)
        return entry

    async def read_frame(self, entry: StoredEncryptedChunk) -> AudioFrame:
        """Read and authenticate an encrypted fallback audio chunk."""
        blob = await self._storage.get_object(entry.key)
        if len(blob) < 1 + _NONCE_BYTES + 16 or blob[:1] != _FORMAT_VERSION:
            msg = "Malformed encrypted audio chunk"
            raise ValueError(msg)
        nonce = blob[1 : 1 + _NONCE_BYTES]
        ciphertext = blob[1 + _NONCE_BYTES :]
        aad = _audio_aad(self._session_id, entry.start_ms, entry.end_ms)
        pcm = self._aesgcm.decrypt(nonce, ciphertext, aad)
        return AudioFrame(start_ms=entry.start_ms, end_ms=entry.end_ms, payload=pcm)

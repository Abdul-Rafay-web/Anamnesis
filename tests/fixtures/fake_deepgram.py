"""Deterministic Fake Deepgram Nova-3 Medical server with mid-sentence chaos injection.

Models Deepgram's exact streaming acoustic contract:
  - Every connection measures word `start` / `end` seconds RELATIVE to the audio sent
    on *that* connection (starting at `0.0s` per socket).
  - Supports scripted interim emissions, `is_final` chunks, `speech_final`, `UtteranceEnd`,
    `KeepAlive` counting, graceful `Finalize` -> `CloseStream`, connection-failure outages,
    and mid-sentence socket kills (`drop_on_conn_at_ms`) to prove zero-word-loss replay!
"""

from __future__ import annotations

import asyncio
import json
import struct
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from anamnesis.gateway.ring_buffer import BYTES_PER_MS, STANDARD_FRAME_BYTES

_FRAME_MAGIC = 0x5A17  # 16-bit marker allowing exact acoustic timestamp recovery on replay


def make_stamped_pcm_frame(start_ms: int, duration_ms: int = 100) -> bytes:
    """Create a valid 16 kHz mono int16 PCM frame stamped at every 1 ms (32-byte) boundary."""
    blocks = [
        struct.pack("<HI", _FRAME_MAGIC, start_ms + ms_offset) + b"\x00" * (BYTES_PER_MS - 6)
        for ms_offset in range(duration_ms)
    ]
    return b"".join(blocks)


def extract_frame_start_ms(payload: bytes) -> int | None:
    """Recover embedded acoustic `start_ms` from a stamped synthetic PCM16 frame."""
    if len(payload) >= 6:
        magic, start_ms = struct.unpack("<HI", payload[:6])
        if magic == _FRAME_MAGIC:
            return int(start_ms)
    return None


@dataclass(frozen=True, slots=True)
class ScriptedWord:
    """Word scheduled at exact session-audio millisecond coordinates."""

    word: str
    punctuated_word: str
    start_ms: int
    end_ms: int
    speaker: int = 0
    confidence: float = 0.96
    speaker_confidence: float = 0.94


@dataclass(frozen=True, slots=True)
class ScriptedChunk:
    """One Deepgram `Results` emission triggered once audio reaches `trigger_at_ms`."""

    trigger_at_ms: int
    words: tuple[ScriptedWord, ...]
    is_final: bool = True
    speech_final: bool = False
    emit_utterance_end: bool = False


class FakeDeepgramSocket:
    """Single simulated Deepgram WebSocket connection."""

    def __init__(
        self,
        server: FakeDeepgramServer,
        conn_index: int,
        drop_after_audio_ms: int | None,
    ) -> None:
        self._server = server
        self._conn_index = conn_index
        self._drop_after_audio_ms = drop_after_audio_ms
        self._queue: asyncio.Queue[str | BaseException | None] = asyncio.Queue()
        self._origin_ms: int | None = None
        self._conn_bytes = 0
        self._emitted_chunk_indices: set[int] = set()
        self._closed = False

    async def send(self, data: bytes | str) -> None:
        if self._closed:
            msg = "FakeDeepgramSocket is closed"
            raise ConnectionResetError(msg)

        if isinstance(data, str):
            ctrl = json.loads(data)
            ctrl_type = ctrl.get("type")
            if ctrl_type == "KeepAlive":
                self._server.keepalive_count += 1
            elif ctrl_type == "Finalize":
                self._server.finalize_count += 1
                self._emit_eligible_chunks(force_up_to_ms=self._current_acoustic_ms())
                await self._queue.put(None)
            elif ctrl_type == "CloseStream":
                self._server.close_stream_count += 1
                self._closed = True
                await self._queue.put(None)
            return

        if self._origin_ms is None:
            stamped = extract_frame_start_ms(data)
            self._origin_ms = stamped if stamped is not None else 0

        self._conn_bytes += len(data)
        conn_elapsed_ms = self._conn_bytes // BYTES_PER_MS
        acoustic_now_ms = self._origin_ms + conn_elapsed_ms

        # Chaos fault: sever connection mid-sentence before remaining chunks emit!
        if self._drop_after_audio_ms is not None and acoustic_now_ms >= self._drop_after_audio_ms:
            self._closed = True
            err = ConnectionResetError(
                f"Simulated Deepgram socket drop on conn #{self._conn_index} at {acoustic_now_ms}ms"
            )
            await self._queue.put(err)
            raise err

        self._emit_eligible_chunks(force_up_to_ms=acoustic_now_ms)

    def _current_acoustic_ms(self) -> int:
        origin = self._origin_ms if self._origin_ms is not None else 0
        return origin + (self._conn_bytes // BYTES_PER_MS)

    def _emit_eligible_chunks(self, *, force_up_to_ms: int) -> None:
        origin = self._origin_ms if self._origin_ms is not None else 0
        for idx, chunk in enumerate(self._server.chunks):
            if idx in self._emitted_chunk_indices:
                continue
            # Only emit chunks whose words occur in the audio sent on THIS connection
            if not chunk.words:
                continue
            if chunk.words[-1].end_ms <= origin:
                self._emitted_chunk_indices.add(idx)
                continue
            if chunk.trigger_at_ms <= force_up_to_ms:
                self._emitted_chunk_indices.add(idx)
                visible_words = [w for w in chunk.words if w.end_ms > origin]
                if not visible_words:
                    continue
                rel_words = [
                    {
                        "word": w.word,
                        "punctuated_word": w.punctuated_word,
                        "start": round(max(0, w.start_ms - origin) / 1_000.0, 3),
                        "end": round(max(1, w.end_ms - origin) / 1_000.0, 3),
                        "confidence": w.confidence,
                        "speaker": w.speaker,
                        "speaker_confidence": w.speaker_confidence,
                    }
                    for w in visible_words
                ]
                transcript = " ".join(w.punctuated_word for w in visible_words)
                msg: dict[str, Any] = {
                    "type": "Results",
                    "is_final": chunk.is_final,
                    "speech_final": chunk.speech_final,
                    "channel": {
                        "alternatives": [
                            {
                                "transcript": transcript,
                                "confidence": visible_words[0].confidence,
                                "words": rel_words,
                            }
                        ]
                    },
                }
                self._queue.put_nowait(json.dumps(msg))
                if chunk.emit_utterance_end:
                    self._queue.put_nowait(json.dumps({"type": "UtteranceEnd"}))

    def __aiter__(self) -> AsyncIterator[bytes | str]:
        return self._iter_messages()

    async def _iter_messages(self) -> AsyncIterator[bytes | str]:
        while True:
            item = await self._queue.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            yield item

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._queue.put(None)


@dataclass
class FakeDeepgramServer:
    """Scriptable in-process Deepgram streaming server with chaos hooks."""

    chunks: list[ScriptedChunk] = field(default_factory=list)
    drop_schedule_ms: dict[int, int] = field(default_factory=dict)
    fail_connect_attempts: int = 0

    connect_urls: list[str] = field(default_factory=list)
    connect_headers: list[dict[str, str]] = field(default_factory=list)
    connections_opened: int = 0
    keepalive_count: int = 0
    finalize_count: int = 0
    close_stream_count: int = 0
    _failed_so_far: int = 0

    async def connect(self, url: str, headers: dict[str, str]) -> FakeDeepgramSocket:
        self.connect_urls.append(url)
        self.connect_headers.append(dict(headers))
        if self._failed_so_far < self.fail_connect_attempts:
            self._failed_so_far += 1
            msg = f"Simulated upstream Deepgram outage ({self._failed_so_far})"
            raise OSError(msg)

        conn_idx = self.connections_opened
        self.connections_opened += 1
        drop_at = self.drop_schedule_ms.get(conn_idx)
        return FakeDeepgramSocket(self, conn_index=conn_idx, drop_after_audio_ms=drop_at)


__all__ = [
    "STANDARD_FRAME_BYTES",
    "FakeDeepgramServer",
    "FakeDeepgramSocket",
    "ScriptedChunk",
    "ScriptedWord",
    "extract_frame_start_ms",
    "make_stamped_pcm_frame",
]

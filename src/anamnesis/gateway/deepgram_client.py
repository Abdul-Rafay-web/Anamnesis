"""Resilient Deepgram Nova-3 Medical streaming client with zero-loss ring-buffer replay.

Key production invariants (LLD v2.0 Section 3):
  1. API key stays strictly server-side (`Authorization: Token <key>` header, never URL).
  2. Up to 100 plain clinic `keyterm` query params; weight syntax (`:`) is rejected.
  3. On unexpected socket drop:
     - Reconnects with `[0.25, 0.5, 1.0, 2.0]`s backoff.
     - Records `connection_offset_ms = replay_start_ms` so Deepgram's relative word times
       map seamlessly back onto the session's monotonic audio clock.
     - Replays `ring_buffer.slice_from(last_committed_word_end_ms)` so zero spoken words
       are lost across mid-sentence disconnects.
  4. If Deepgram remains unreachable past `max_outage_seconds` (10.0s), switches cleanly
     to `EncryptedAudioFallbackSink` and notifies the client (`degraded=True`).
  5. Sends `{"type": "KeepAlive"}` every 5s while paused, and executes the graceful
     `{"type": "Finalize"}` -> drain trailing finals -> `{"type": "CloseStream"}` handshake.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, Protocol
from urllib.parse import urlencode

import structlog
import websockets.asyncio.client as ws_client

from anamnesis.config import DeepgramSettings
from anamnesis.domain.errors import ValidationError
from anamnesis.gateway.fallback_sink import EncryptedAudioFallbackSink
from anamnesis.gateway.ring_buffer import AudioFrame, AudioRingBuffer
from anamnesis.observability.metrics import DEEPGRAM_RECONNECTS_TOTAL

logger = structlog.get_logger(__name__)

MAX_DEEPGRAM_KEYTERMS = 100
DEFAULT_BACKOFF_SCHEDULE_S: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0)


class DeepgramSocketLike(Protocol):
    """Minimal async WebSocket transport contract for live Deepgram and FakeDeepgram."""

    async def send(self, data: bytes | str) -> None: ...
    def __aiter__(self) -> AsyncIterator[bytes | str]: ...
    async def close(self) -> None: ...


DeepgramTransportFactory = Callable[
    [str, dict[str, str]],
    Awaitable[DeepgramSocketLike],
]


def validate_keyterms(keyterms: list[str] | tuple[str, ...]) -> list[str]:
    """Validate Deepgram Nova-3 Medical keyterm list (<= 100 plain terms, no weight colons)."""
    if len(keyterms) > MAX_DEEPGRAM_KEYTERMS:
        msg = f"Deepgram supports at most {MAX_DEEPGRAM_KEYTERMS} keyterms, got {len(keyterms)}"
        raise ValidationError(msg)
    cleaned: list[str] = []
    for raw in keyterms:
        term = raw.strip()
        if not term:
            continue
        if ":" in term:
            msg = f"Deepgram keyterms must be plain terms without weight syntax: {term!r}"
            raise ValidationError(msg)
        cleaned.append(term)
    return cleaned


def build_deepgram_query_params(
    settings: DeepgramSettings,
    keyterms: list[str] | tuple[str, ...] = (),
) -> list[tuple[str, str]]:
    """Build exact Deepgram Nova-3 Medical query parameter list."""
    validated_terms = validate_keyterms(keyterms)
    params: list[tuple[str, str]] = [
        ("model", settings.model),
        ("language", settings.language),
        ("encoding", "linear16"),
        ("sample_rate", str(settings.sample_rate_hz)),
        ("channels", "1"),
        ("interim_results", "true"),
        ("smart_format", "true"),
        ("diarize", "true"),
        ("endpointing", str(settings.endpointing_ms)),
        ("utterance_end_ms", str(settings.utterance_end_ms)),
        ("vad_events", "true"),
        ("mip_opt_out", "true" if settings.mip_opt_out else "false"),
    ]
    params.extend(("keyterm", term) for term in validated_terms)
    return params


def build_deepgram_ws_url(
    settings: DeepgramSettings,
    keyterms: list[str] | tuple[str, ...] = (),
) -> str:
    """Construct full `wss://.../v1/listen?...` URL with encoded query parameters."""
    query = urlencode(build_deepgram_query_params(settings, keyterms))
    separator = "&" if "?" in settings.url else "?"
    return f"{settings.url}{separator}{query}"


async def default_deepgram_transport(
    url: str,
    headers: dict[str, str],
) -> DeepgramSocketLike:
    """Open a real TLS WebSocket to Deepgram with per-message compression off and TCP_NODELAY."""
    conn = await ws_client.connect(
        url,
        additional_headers=headers,
        compression=None,  # Raw PCM16 is incompressible; deflate only wastes CPU!
        max_size=2 * 1024 * 1024,
    )
    transport = getattr(conn, "transport", None)
    if transport is not None:
        raw_sock = transport.get_extra_info("socket")
        if raw_sock is not None:
            with contextlib.suppress(OSError):
                raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return conn


OnDeepgramEvent = Callable[[dict[str, Any], int], Awaitable[None]]
OnDegradedChange = Callable[[bool, str], Awaitable[None]]


class DeepgramStreamingSession:
    """Manages one clinical session's upstream Deepgram socket, reconnect replay, and fallback."""

    def __init__(
        self,
        *,
        settings: DeepgramSettings,
        ring_buffer: AudioRingBuffer,
        on_event: OnDeepgramEvent,
        watermark_fn: Callable[[], int],
        keyterms: list[str] | tuple[str, ...] = (),
        fallback_sink: EncryptedAudioFallbackSink | None = None,
        on_degraded_change: OnDegradedChange | None = None,
        transport_factory: DeepgramTransportFactory = default_deepgram_transport,
        backoff_schedule_s: tuple[float, ...] = DEFAULT_BACKOFF_SCHEDULE_S,
        max_outage_seconds: float = 10.0,
        finalize_timeout_s: float = 2.0,
    ) -> None:
        self._url = build_deepgram_ws_url(settings, keyterms)
        self._headers = {"Authorization": f"Token {settings.api_key.get_secret_value()}"}
        self._ring = ring_buffer
        self._on_event = on_event
        self._watermark_fn = watermark_fn
        self._fallback_sink = fallback_sink
        self._on_degraded_change = on_degraded_change
        self._transport_factory = transport_factory
        self._backoff_schedule = backoff_schedule_s
        self._max_outage_s = max_outage_seconds
        self._finalize_timeout_s = finalize_timeout_s

        self._ws: DeepgramSocketLike | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._send_lock = asyncio.Lock()
        self._connection_offset_ms = 0
        self._closing = False
        self._degraded = False
        self._reconnect_count = 0
        self._idle_event = asyncio.Event()
        self._bg_tasks: set[asyncio.Task[None]] = set()

    @property
    def connection_offset_ms(self) -> int:
        return self._connection_offset_ms

    @property
    def reconnect_count(self) -> int:
        return self._reconnect_count

    @property
    def degraded(self) -> bool:
        return self._degraded

    async def start(self) -> None:
        """Establish initial Deepgram streaming connection."""
        await self._connect_with_retry(initial=True)

    async def send_audio(self, frame: AudioFrame) -> None:
        """Forward a PCM16 frame to Deepgram, reconnecting + replaying or falling back on error."""
        if self._closing:
            return
        async with self._send_lock:
            if self._degraded or self._ws is None:
                if self._fallback_sink is not None:
                    await self._fallback_sink.write_frame(frame)
                return
            try:
                await self._ws.send(frame.payload)
            except Exception:
                await self._recover_from_disconnect(failed_frame=frame)

    async def send_keepalive(self) -> None:
        """Send Deepgram `KeepAlive` JSON frame during paused visits."""
        if self._closing or self._degraded or self._ws is None:
            return
        async with self._send_lock:
            if self._ws is not None:
                with contextlib.suppress(Exception):
                    await self._ws.send(json.dumps({"type": "KeepAlive"}))

    async def finalize_and_close(self) -> None:
        """Flush buffered server-side ASR audio via `Finalize`, drain finals, and `CloseStream`."""
        self._closing = True
        ws = self._ws
        if ws is not None and not self._degraded:
            with contextlib.suppress(Exception):
                await ws.send(json.dumps({"type": "Finalize"}))
                if self._reader_task is not None:
                    await asyncio.wait(
                        [self._reader_task],
                        timeout=self._finalize_timeout_s,
                    )
                await ws.send(json.dumps({"type": "CloseStream"}))
        await self._close_current_socket()

    async def _connect_with_retry(self, *, initial: bool) -> bool:
        started_monotonic = time.monotonic()
        attempt = 0

        while not self._closing:
            try:
                ws = await self._transport_factory(self._url, self._headers)
                if initial:
                    self._connection_offset_ms = self._ring.current_ms
                    replay_frames: list[AudioFrame] = []
                else:
                    watermark_ms = self._watermark_fn()
                    replay_frames = self._ring.slice_from(watermark_ms)
                    self._connection_offset_ms = (
                        replay_frames[0].start_ms if replay_frames else self._ring.current_ms
                    )
                    self._reconnect_count += 1
                    DEEPGRAM_RECONNECTS_TOTAL.inc()

                self._ws = ws
                self._reader_task = asyncio.create_task(
                    self._read_loop(ws, self._connection_offset_ms)
                )

                for rf in replay_frames:
                    await ws.send(rf.payload)

                if self._degraded:
                    self._degraded = False
                    if self._on_degraded_change is not None:
                        await self._on_degraded_change(False, "deepgram_reconnected")
                return True
            except Exception as exc:
                elapsed = time.monotonic() - started_monotonic
                logger.warning(
                    "gateway.deepgram.connect_failed",
                    attempt=attempt + 1,
                    elapsed_s=round(elapsed, 3),
                    exc_type=type(exc).__name__,
                )
                if elapsed >= self._max_outage_s:
                    await self._enter_fallback_mode()
                    return False
                delay = self._backoff_schedule[min(attempt, len(self._backoff_schedule) - 1)]
                remaining = max(0.0, self._max_outage_s - elapsed)
                await asyncio.sleep(min(delay, remaining))
                attempt += 1
        return False

    async def _recover_from_disconnect(self, *, failed_frame: AudioFrame | None = None) -> None:
        await self._close_current_socket()
        reconnected = await self._connect_with_retry(initial=False)
        if not reconnected and failed_frame is not None and self._fallback_sink is not None:
            # Also persist any buffered ring window since the last committed word!
            for rf in self._ring.slice_from(self._watermark_fn()):
                await self._fallback_sink.write_frame(rf)

    async def _enter_fallback_mode(self) -> None:
        if not self._degraded:
            self._degraded = True
            logger.error("gateway.deepgram.entered_fallback_mode")
            if self._on_degraded_change is not None:
                await self._on_degraded_change(
                    True,
                    "transcription_paused_buffering_encrypted_audio",
                )

    async def _read_loop(self, ws: DeepgramSocketLike, bound_offset_ms: int) -> None:
        try:
            async for raw_msg in ws:
                text_msg = raw_msg.decode("utf-8") if isinstance(raw_msg, bytes) else raw_msg
                payload = json.loads(text_msg)
                if isinstance(payload, dict):
                    await asyncio.shield(self._on_event(payload, bound_offset_ms))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self._closing and ws is self._ws:
                logger.warning(
                    "gateway.deepgram.reader_dropped",
                    exc_type=type(exc).__name__,
                )
                # Trigger asynchronous reconnect if no audio send is currently holding the lock
                bg = asyncio.create_task(self._background_reconnect_from_reader(ws))
                self._bg_tasks.add(bg)
                bg.add_done_callback(self._bg_tasks.discard)
        finally:
            self._idle_event.set()

    async def _background_reconnect_from_reader(self, dropped_ws: DeepgramSocketLike) -> None:
        async with self._send_lock:
            if self._closing or self._ws is not dropped_ws:
                return
            await self._recover_from_disconnect()

    async def _close_current_socket(self) -> None:
        ws = self._ws
        reader = self._reader_task
        self._ws = None
        self._reader_task = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        if reader is not None and reader is not asyncio.current_task():
            # `ws.close()` already closed the stream; let any in-flight turn persistence finish
            with contextlib.suppress(Exception):
                await asyncio.wait([reader], timeout=0.5)
            if not reader.done():
                reader.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await reader

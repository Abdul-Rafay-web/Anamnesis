/**
 * Browser WebSocket audio streaming client with first-frame JSON auth and 2s backpressure guard.
 *
 * Security & Reliability invariants:
 *   1. NEVER put JWT access tokens in the WebSocket URL query string (`?token=...` leaks into
 *      reverse-proxy and load-balancer access logs). Authenticate via the very first JSON frame.
 *   2. Monitor `ws.bufferedAmount`: > 64,000 bytes (2 seconds of 16 kHz mono int16 PCM) triggers
 *      a live connection degradation callback instead of silently dropping speech.
 */

import { BYTES_PER_FRAME } from "./fir_coeffs.js";

export const BYTES_PER_SECOND_16K_PCM16 = 32_000;
export const BACKPRESSURE_WARN_BYTES = BYTES_PER_SECOND_16K_PCM16 * 2; // 64,000 bytes = 2.0 s

export interface GatewayClientCallbacks {
  onReady?: (sessionId: string) => void;
  onInterimTranscript?: (speaker: number, text: string) => void;
  onFinalSegment?: (segment: {
    seq: number;
    speaker: number;
    role: string;
    start_ms: number;
    end_ms: number;
    text: string;
  }) => void;
  onBackpressureChange?: (bufferedBytes: number, degraded: boolean) => void;
  onGatewayEvent?: (payload: Record<string, unknown>) => void;
  onError?: (reason: string) => void;
}

export class ClinicalAudioGatewayClient {
  private ws: WebSocket | null = null;
  private degraded = false;
  private authenticated = false;

  constructor(
    private readonly gatewayWsUrl: string,
    private readonly callbacks: GatewayClientCallbacks = {},
  ) {
    if (gatewayWsUrl.includes("token=")) {
      throw new Error("Security violation: never pass JWT tokens in WebSocket query parameters");
    }
  }

  public connect(accessToken: string, lastSeenSeq = 0): void {
    const socket = new WebSocket(this.gatewayWsUrl);
    socket.binaryType = "arraybuffer";
    this.ws = socket;

    socket.onopen = () => {
      socket.send(
        JSON.stringify({
          type: "auth",
          access_token: accessToken,
          last_seen_seq: lastSeenSeq,
        }),
      );
    };

    socket.onmessage = (ev: MessageEvent<string>) => {
      const msg = JSON.parse(ev.data) as Record<string, unknown>;
      const msgType = String(msg.type ?? "");
      if (msgType === "session.ready") {
        this.authenticated = true;
        this.callbacks.onReady?.(String(msg.session_id ?? ""));
      } else if (msgType === "transcript.interim") {
        this.callbacks.onInterimTranscript?.(Number(msg.speaker ?? 0), String(msg.text ?? ""));
      } else if (msgType === "transcript.final") {
        this.callbacks.onFinalSegment?.(
          msg as {
            seq: number;
            speaker: number;
            role: string;
            start_ms: number;
            end_ms: number;
            text: string;
          },
        );
      } else {
        this.callbacks.onGatewayEvent?.(msg);
      }
    };

    socket.onerror = () => {
      this.callbacks.onError?.("websocket_transport_error");
    };
  }

  public sendPcmFrame(pcmBuffer: ArrayBuffer): void {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN || !this.authenticated) {
      return;
    }
    if (pcmBuffer.byteLength !== BYTES_PER_FRAME) {
      // Allow partial flush frames at end-of-session, but must be whole int16 samples
      if (pcmBuffer.byteLength % 2 !== 0) {
        throw new Error(`PCM16 frame must have even byte length, got ${pcmBuffer.byteLength}`);
      }
    }
    this.ws.send(pcmBuffer);

    const buffered = this.ws.bufferedAmount;
    const nowDegraded = buffered > BACKPRESSURE_WARN_BYTES;
    if (nowDegraded !== this.degraded) {
      this.degraded = nowDegraded;
      this.callbacks.onBackpressureChange?.(buffered, nowDegraded);
    }
  }

  public sendControl(action: "pause" | "resume" | "finalize"): void {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ type: action }));
    }
  }

  public close(): void {
    this.ws?.close(1000, "client_closed");
    this.ws = null;
    this.authenticated = false;
  }
}


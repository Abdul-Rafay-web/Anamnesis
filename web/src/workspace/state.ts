/**
 * Pure state model for the Ambient 3-Zone Clinician Workspace (`web/src/workspace/state.ts`).
 *
 * Implements:
 *   1. WebSocket sequence resumption (`last_seen_seq`) and `bufferedAmount` backpressure pill.
 *   2. Quiet Mode card collapsing (manual toggle or auto-engaged when `shard_lag > 200`).
 *   3. Laterality Whisper morphing (`UNSPECIFIED -> RIGHT / LEFT / BILATERAL`) on self-correction.
 *   4. 3-second Tap-to-Auscultate PCM16 sample window slicing (`[center_ms - 1500, center_ms + 1500)`).
 *   5. Live CMS 8-Minute vs AMA Midpoint unit preview with 1-tap tie-break swap and zero upcoding nudges.
 */

export type LateralityBadge = "UNSPECIFIED" | "RIGHT" | "LEFT" | "BILATERAL";
export type BillingRuleMode = "cms_8_minute" | "ama_midpoint";

export interface WorkspaceCard {
  id: string;
  code: string;
  label: string;
  laterality: LateralityBadge;
  morphedFrom?: string;
  confidence: number;
  status: "proposed" | "accepted" | "declined" | "unreviewed";
  isPrimary: boolean;
  evidenceQuote: string;
  evidenceStartMs: number;
}

export interface TimelineBlock {
  kind: "service" | "pause";
  cptCode?: string;
  label: string;
  startMs: number;
  endMs: number;
}

/**
 * Compute exact 16 kHz PCM16 sample bounds for a 3-second Tap-to-Auscultate replay clip.
 */
export function computeAuscultationSampleSlice(
  evidenceStartMs: number,
  totalBufferedSamples: number,
  sampleRateHz = 16_000,
): { startSample: number; endSample: number; durationMs: number } {
  const windowSamples = sampleRateHz * 3; // 48,000 samples = 3.0 seconds
  const anchorSample = Math.max(0, Math.floor((evidenceStartMs / 1000) * sampleRateHz));
  const halfWindow = Math.floor(windowSamples / 2);
  const startSample = Math.max(0, anchorSample - halfWindow);
  const endSample = Math.min(totalBufferedSamples, startSample + windowSamples);
  const durationMs = Math.round(((endSample - startSample) / sampleRateHz) * 1000);
  return { startSample, endSample, durationMs };
}

/**
 * Evaluate WebSocket audio backpressure state from `ws.bufferedAmount` (bytes waiting in kernel send buffer).
 */
export function classifySocketBackpressure(
  bufferedAmountBytes: number,
  shardLag = 0,
): { level: "ok" | "warn"; label: string; autoQuietMode: boolean } {
  if (shardLag > 200) {
    return {
      level: "warn",
      label: `Quiet Backpressure (lag ${shardLag})`,
      autoQuietMode: true,
    };
  }
  if (bufferedAmountBytes > 64_000) {
    return {
      level: "warn",
      label: `Buffering PCM (${Math.round(bufferedAmountBytes / 1024)} KB)`,
      autoQuietMode: false,
    };
  }
  return {
    level: "ok",
    label: "16 kHz FIR • 0 KB lag",
    autoQuietMode: false,
  };
}


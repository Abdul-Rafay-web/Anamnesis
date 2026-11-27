/**
 * 31-tap Hamming-windowed sinc low-pass FIR filter and 48 kHz -> 16 kHz PCM16 decimator.
 *
 * Why this exists (Safeguard #5 — Anti-Aliasing):
 *   Browser microphones typically capture at 48,000 Hz, while Deepgram Nova-3 Medical
 *   operates at 16,000 Hz (whose Nyquist ceiling is 8,000 Hz).
 *   Naively keeping every 3rd sample without filtering causes high-frequency sibilants
 *   ("s", "sh", "ch" around 9–14 kHz) to fold backward ("alias") into the 2–7 kHz human
 *   speech band as synthetic distortion.
 *   Applying a linear-phase 31-tap FIR filter (cutoff fc = 7,200 Hz at fs = 48,000 Hz)
 *   attenuates frequencies above 8 kHz before 3:1 decimation.
 */

export const INPUT_SAMPLE_RATE_HZ = 48_000;
export const TARGET_SAMPLE_RATE_HZ = 16_000;
export const DECIMATION_FACTOR = 3;
export const FIR_CUTOFF_HZ = 7_200;
export const FIR_TAP_COUNT = 31;
export const FRAME_DURATION_MS = 100;
export const SAMPLES_PER_FRAME = (TARGET_SAMPLE_RATE_HZ * FRAME_DURATION_MS) / 1_000; // 1,600
export const BYTES_PER_FRAME = SAMPLES_PER_FRAME * 2; // 3,200 bytes (int16 little-endian)

/**
 * Compute normalized 31-tap Hamming-windowed sinc low-pass coefficients (sum = 1.0).
 */
export function buildHammingLowPassCoeffs(
  numTaps: number = FIR_TAP_COUNT,
  cutoffHz: number = FIR_CUTOFF_HZ,
  sampleRateHz: number = INPUT_SAMPLE_RATE_HZ,
): Float32Array {
  if (numTaps % 2 === 0 || numTaps < 3) {
    throw new Error("FIR tap count must be an odd integer >= 3");
  }
  const coeffs = new Float64Array(numTaps);
  const center = (numTaps - 1) / 2;
  const normalizedCutoff = cutoffHz / sampleRateHz; // 0.15 for 7200 / 48000
  let gainSum = 0.0;

  for (let n = 0; n < numTaps; n++) {
    const k = n - center;
    const sinc =
      k === 0
        ? 2.0 * normalizedCutoff
        : Math.sin(2.0 * Math.PI * normalizedCutoff * k) / (Math.PI * k);
    const hamming = 0.54 - 0.46 * Math.cos((2.0 * Math.PI * n) / (numTaps - 1));
    const tap = sinc * hamming;
    coeffs[n] = tap;
    gainSum += tap;
  }

  const out = new Float32Array(numTaps);
  for (let n = 0; n < numTaps; n++) {
    out[n] = coeffs[n] / gainSum;
  }
  return out;
}

export const FIR_31_COEFFS: Float32Array = buildHammingLowPassCoeffs();

/**
 * Clamp normalized float32 audio sample [-1.0, 1.0] to signed 16-bit PCM [-32768, 32767].
 */
export function floatToPcm16Sample(sample: number): number {
  const clamped = sample < -1.0 ? -1.0 : sample > 1.0 ? 1.0 : sample;
  return clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
}


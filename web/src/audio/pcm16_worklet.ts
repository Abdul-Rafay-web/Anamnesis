/**
 * Real-time Web Audio `AudioWorkletProcessor` performing zero-allocation 31-tap FIR
 * anti-aliased decimation (48 kHz -> 16 kHz) and 100 ms (3,200-byte) PCM16 framing.
 */

import {
  DECIMATION_FACTOR,
  FIR_31_COEFFS,
  FIR_TAP_COUNT,
  SAMPLES_PER_FRAME,
  TARGET_SAMPLE_RATE_HZ,
  floatToPcm16Sample,
} from "./fir_coeffs.js";

// Minimal ambient declarations so TypeScript compiles cleanly without DOM Worklet lib issues
declare abstract class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor(options?: unknown);
  abstract process(
    inputs: Float32Array[][],
    outputs: Float32Array[][],
    parameters: Record<string, Float32Array>,
  ): boolean;
}
declare function registerProcessor(
  name: string,
  processorCtor: new (options?: unknown) => AudioWorkletProcessor,
): void;
declare const sampleRate: number;

export class StatefulFirDecimator {
  private readonly coeffs: Float32Array = FIR_31_COEFFS;
  private readonly history: Float32Array = new Float32Array(FIR_TAP_COUNT - 1);
  private phaseOffset = 0;
  private resamplePos = 0.0;
  private prevSample = 0.0;
  private pcmFrame: Int16Array = new Int16Array(SAMPLES_PER_FRAME);
  private pcmWriteIdx = 0;
  private readonly inputRateHz: number;

  constructor(inputRateHz: number) {
    this.inputRateHz = inputRateHz;
  }

  /**
   * Push mono float32 samples and invoke `onFrame` for every completed 100 ms (3,200-byte) frame.
   */
  public pushSamples(input: Float32Array, onFrame: (pcmBytes: ArrayBuffer) => void): void {
    if (this.inputRateHz === 48_000) {
      this.process48kPolyphase(input, onFrame);
    } else if (this.inputRateHz === TARGET_SAMPLE_RATE_HZ) {
      this.process16kPassthrough(input, onFrame);
    } else {
      this.processArbitraryRate(input, onFrame);
    }
  }

  private emitSample(filtered: number, onFrame: (pcmBytes: ArrayBuffer) => void): void {
    this.pcmFrame[this.pcmWriteIdx++] = floatToPcm16Sample(filtered);
    if (this.pcmWriteIdx === SAMPLES_PER_FRAME) {
      const completed = this.pcmFrame.buffer;
      this.pcmFrame = new Int16Array(SAMPLES_PER_FRAME);
      this.pcmWriteIdx = 0;
      onFrame(completed);
    }
  }

  /**
   * Polyphase 3:1 FIR decimation: evaluates the 31-tap dot product ONLY at every 3rd input sample,
   * cutting CPU multiply-accumulates by 3x compared to filtering every sample first.
   */
  private process48kPolyphase(
    input: Float32Array,
    onFrame: (pcmBytes: ArrayBuffer) => void,
  ): void {
    const histLen = FIR_TAP_COUNT - 1; // 30
    const len = input.length;
    let idx = this.phaseOffset;

    while (idx < len) {
      let acc = 0.0;
      for (let tap = 0; tap < FIR_TAP_COUNT; tap++) {
        const srcIdx = idx - tap;
        const sample = srcIdx >= 0 ? input[srcIdx] : this.history[histLen + srcIdx];
        acc += this.coeffs[tap] * sample;
      }
      this.emitSample(acc, onFrame);
      idx += DECIMATION_FACTOR;
    }

    this.phaseOffset = idx - len;

    // Update 30-sample rolling history tail without allocating
    if (len >= histLen) {
      this.history.set(input.subarray(len - histLen));
    } else {
      this.history.copyWithin(0, len);
      this.history.set(input, histLen - len);
    }
  }

  private process16kPassthrough(
    input: Float32Array,
    onFrame: (pcmBytes: ArrayBuffer) => void,
  ): void {
    for (let i = 0; i < input.length; i++) {
      this.emitSample(input[i], onFrame);
    }
  }

  private processArbitraryRate(
    input: Float32Array,
    onFrame: (pcmBytes: ArrayBuffer) => void,
  ): void {
    const ratio = this.inputRateHz / TARGET_SAMPLE_RATE_HZ;
    const len = input.length;
    while (this.resamplePos < len) {
      const baseIdx = Math.floor(this.resamplePos);
      const frac = this.resamplePos - baseIdx;
      const s0 = baseIdx === 0 ? this.prevSample : input[baseIdx - 1];
      const s1 = input[baseIdx];
      this.emitSample(s0 + frac * (s1 - s0), onFrame);
      this.resamplePos += ratio;
    }
    this.resamplePos -= len;
    if (len > 0) {
      this.prevSample = input[len - 1];
    }
  }
}

export class Pcm16WorkletProcessor extends AudioWorkletProcessor {
  private readonly decimator: StatefulFirDecimator;

  constructor() {
    super();
    this.decimator = new StatefulFirDecimator(sampleRate);
  }

  public override process(inputs: Float32Array[][]): boolean {
    const firstInput = inputs[0];
    if (!firstInput || firstInput.length === 0) {
      return true;
    }
    const monoChannel = firstInput[0];
    if (!monoChannel || monoChannel.length === 0) {
      return true;
    }
    this.decimator.pushSamples(monoChannel, (pcmBuffer) => {
      this.port.postMessage(pcmBuffer, [pcmBuffer]);
    });
    return true;
  }
}

if (typeof registerProcessor === "function") {
  registerProcessor("anamnesis-pcm16-worklet", Pcm16WorkletProcessor);
}


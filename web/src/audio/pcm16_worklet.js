/**
 * Browser-executable 31-tap Hamming-windowed sinc FIR anti-aliasing AudioWorkletProcessor.
 *
 * Performs real-time 48 kHz -> 16 kHz polyphase decimation (7.2 kHz low-pass cutoff) and
 * emits zero-copy 100 ms (1,600 samples / 3,200 bytes) signed little-endian PCM16 frames.
 */

const TARGET_SAMPLE_RATE_HZ = 16000;
const DECIMATION_FACTOR = 3;
const FIR_TAP_COUNT = 31;
const FIR_CUTOFF_HZ = 7200;
const SAMPLES_PER_FRAME = 1600; // 100 ms @ 16 kHz

function buildHammingLowPassCoeffs(numTaps, cutoffHz, inputRateHz) {
  const coeffs = new Float64Array(numTaps);
  const center = (numTaps - 1) / 2;
  const normCutoff = cutoffHz / inputRateHz;
  let gainSum = 0.0;

  for (let n = 0; n < numTaps; n++) {
    const k = n - center;
    const sinc =
      k === 0
        ? 2.0 * normCutoff
        : Math.sin(2.0 * Math.PI * normCutoff * k) / (Math.PI * k);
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

function floatToPcm16(sample) {
  const clamped = sample < -1.0 ? -1.0 : sample > 1.0 ? 1.0 : sample;
  return clamped < 0 ? Math.round(clamped * 32768) : Math.round(clamped * 32767);
}

class AnamnesisPcm16Worklet extends AudioWorkletProcessor {
  constructor() {
    super();
    this.inputRateHz = sampleRate;
    this.coeffs = buildHammingLowPassCoeffs(FIR_TAP_COUNT, FIR_CUTOFF_HZ, 48000);
    this.history = new Float32Array(FIR_TAP_COUNT - 1);
    this.phaseOffset = 0;
    this.resamplePos = 0.0;
    this.prevSample = 0.0;
    this.pcmFrame = new Int16Array(SAMPLES_PER_FRAME);
    this.pcmWriteIdx = 0;
  }

  emitSample(val) {
    this.pcmFrame[this.pcmWriteIdx++] = floatToPcm16(val);
    if (this.pcmWriteIdx === SAMPLES_PER_FRAME) {
      const completed = this.pcmFrame.buffer;
      this.pcmFrame = new Int16Array(SAMPLES_PER_FRAME);
      this.pcmWriteIdx = 0;
      this.port.postMessage(completed, [completed]);
    }
  }

  process48kPolyphase(input) {
    const histLen = FIR_TAP_COUNT - 1;
    const len = input.length;
    let idx = this.phaseOffset;

    while (idx < len) {
      let acc = 0.0;
      for (let tap = 0; tap < FIR_TAP_COUNT; tap++) {
        const srcIdx = idx - tap;
        const sample = srcIdx >= 0 ? input[srcIdx] : this.history[histLen + srcIdx];
        acc += this.coeffs[tap] * sample;
      }
      this.emitSample(acc);
      idx += DECIMATION_FACTOR;
    }

    this.phaseOffset = idx - len;
    if (len >= histLen) {
      this.history.set(input.subarray(len - histLen));
    } else {
      this.history.copyWithin(0, len);
      this.history.set(input, histLen - len);
    }
  }

  processArbitrary(input) {
    const ratio = this.inputRateHz / TARGET_SAMPLE_RATE_HZ;
    const len = input.length;
    while (this.resamplePos < len) {
      const baseIdx = Math.floor(this.resamplePos);
      const frac = this.resamplePos - baseIdx;
      const s0 = baseIdx === 0 ? this.prevSample : input[baseIdx - 1];
      const s1 = input[baseIdx];
      this.emitSample(s0 + frac * (s1 - s0));
      this.resamplePos += ratio;
    }
    this.resamplePos -= len;
    if (len > 0) {
      this.prevSample = input[len - 1];
    }
  }

  process(inputs) {
    const first = inputs[0];
    if (!first || first.length === 0) return true;
    const mono = first[0];
    if (!mono || mono.length === 0) return true;

    if (this.inputRateHz === 48000) {
      this.process48kPolyphase(mono);
    } else if (this.inputRateHz === TARGET_SAMPLE_RATE_HZ) {
      for (let i = 0; i < mono.length; i++) {
        this.emitSample(mono[i]);
      }
    } else {
      this.processArbitrary(mono);
    }
    return true;
  }
}

registerProcessor("anamnesis-pcm16-worklet", AnamnesisPcm16Worklet);

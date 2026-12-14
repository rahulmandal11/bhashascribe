// Turns microphone audio into 16 kHz mono PCM16 frames for the live endpoint.
//
// Runs on the audio rendering thread. Input arrives in 128-sample blocks at the
// device rate (usually 48 kHz); it is low-passed, resampled by linear
// interpolation and posted in frames of `frameMs` together with the level of
// the frame, which drives the meter and the microphone hints.

const TARGET_RATE = 16000;

class PcmCaptureProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const frameMs = options.processorOptions?.frameMs ?? 250;
    this.ratio = sampleRate / TARGET_RATE;
    this.frame = new Int16Array(Math.round((TARGET_RATE * frameMs) / 1000));
    this.filled = 0;
    // Position of the next output sample, in input samples from `prev`.
    this.position = 0;
    this.prev = 0;
    // One-pole low-pass at ~7 kHz keeps the resampler from folding hiss back in.
    const cutoff = Math.min(7000, sampleRate / 2.2);
    this.alpha = 1 - Math.exp((-2 * Math.PI * cutoff) / sampleRate);
    this.smoothed = 0;
    this.sumSquares = 0;
    this.peak = 0;
  }

  process(inputs) {
    const channels = inputs[0];
    if (!channels || channels.length === 0) return true;
    const length = channels[0].length;
    for (let i = 0; i < length; i++) {
      let sample = 0;
      for (let c = 0; c < channels.length; c++) sample += channels[c][i];
      sample /= channels.length;
      this.smoothed += this.alpha * (sample - this.smoothed);
      const current = this.smoothed;

      while (this.position <= 1) {
        const value = this.prev + (current - this.prev) * this.position;
        this.push(value);
        this.position += this.ratio;
      }
      this.position -= 1;
      this.prev = current;
    }
    return true;
  }

  push(value) {
    const clipped = Math.max(-1, Math.min(1, value));
    this.frame[this.filled++] = clipped < 0 ? clipped * 0x8000 : clipped * 0x7fff;
    this.sumSquares += clipped * clipped;
    const magnitude = Math.abs(clipped);
    if (magnitude > this.peak) this.peak = magnitude;
    if (this.filled === this.frame.length) {
      const pcm = this.frame.buffer.slice(0);
      this.port.postMessage(
        { pcm, rms: Math.sqrt(this.sumSquares / this.filled), peak: this.peak },
        [pcm],
      );
      this.filled = 0;
      this.sumSquares = 0;
      this.peak = 0;
    }
  }
}

registerProcessor("pcm-capture", PcmCaptureProcessor);

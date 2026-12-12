"""Signal-level degradations used both for training augmentation and robustness tests.

Evaluation imports the same primitives so "phone channel" or "10 dB SNR" mean
exactly the same thing in training and in the benchmark.
"""

import io
from dataclasses import dataclass, field
from typing import Literal

import av
import numpy as np
import numpy.typing as npt
import soxr
from pydantic import BaseModel, ConfigDict, Field
from scipy.signal import butter, sosfiltfilt

from bhashascribe_train.data.audio import decode_audio
from bhashascribe_train.data.schema import SAMPLING_RATE
from bhashascribe_train.noise_bank import NoiseBank

FloatArray = npt.NDArray[np.float32]

_EPS = 1e-10


def _power(x: npt.NDArray[np.floating]) -> float:
    return float(np.mean(np.square(x, dtype=np.float64)))


def fit_length(noise: FloatArray, length: int, rng: np.random.Generator) -> FloatArray:
    """Loop or crop `noise` to `length` samples starting at a random offset."""
    if len(noise) == 0:
        raise ValueError("empty noise clip")
    if len(noise) < length:
        noise = np.tile(noise, int(np.ceil(length / len(noise))) + 1)
    start = int(rng.integers(0, len(noise) - length + 1))
    return noise[start : start + length]


def mix_at_snr(
    speech: FloatArray, noise: FloatArray, snr_db: float, rng: np.random.Generator
) -> FloatArray:
    """Add `noise` to `speech` so that 10*log10(P_speech / P_noise) == snr_db."""
    noise = fit_length(noise, len(speech), rng)
    p_speech, p_noise = _power(speech), _power(noise)
    if p_speech < _EPS or p_noise < _EPS:
        return speech.astype(np.float32, copy=True)
    scale = np.sqrt(p_speech / (p_noise * 10 ** (snr_db / 10)))
    mixed = speech + scale * noise
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak
    return np.asarray(mixed, dtype=np.float32)


def telephone_channel(audio: FloatArray, sr: int = SAMPLING_RATE) -> FloatArray:
    """Narrowband phone line: 300-3400 Hz band-pass and an 8 kHz round trip."""
    sos = butter(4, [300, 3400], btype="bandpass", fs=sr, output="sos")
    narrow = sosfiltfilt(sos, audio).astype(np.float32)
    down = soxr.resample(narrow, sr, 8_000, quality="HQ")
    return np.asarray(soxr.resample(down, 8_000, sr, quality="HQ"), dtype=np.float32)


Codec = Literal["mp3", "opus"]
_CODECS: dict[Codec, tuple[str, str]] = {"mp3": ("libmp3lame", "mp3"), "opus": ("libopus", "ogg")}


def codec_roundtrip(
    audio: FloatArray, codec: Codec, bitrate_kbps: int, sr: int = SAMPLING_RATE
) -> FloatArray:
    """Encode to a low-bitrate lossy codec and decode back (voice notes, VoIP)."""
    encoder, container_format = _CODECS[codec]
    # Opus only accepts 8/12/16/24/48 kHz; 16 kHz input is fine for both codecs.
    buf = io.BytesIO()
    with av.open(buf, mode="w", format=container_format) as out:
        stream = out.add_stream(encoder, rate=sr, layout="mono")
        assert isinstance(stream, av.AudioStream)
        stream.bit_rate = bitrate_kbps * 1000
        frame = av.AudioFrame.from_ndarray(
            np.clip(audio, -1.0, 1.0).astype(np.float32).reshape(1, -1), format="flt", layout="mono"
        )
        frame.sample_rate = sr
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    decoded = decode_audio(buf.getvalue(), None, target_sr=sr)
    # Encoders add priming samples; keep the original length so labels stay aligned in time.
    if len(decoded) >= len(audio):
        return decoded[: len(audio)]
    return np.asarray(np.pad(decoded, (0, len(audio) - len(decoded))), dtype=np.float32)


def change_gain(audio: FloatArray, gain_db: float) -> FloatArray:
    return np.asarray(
        np.clip(audio * np.float32(10 ** (gain_db / 20)), -1.0, 1.0), dtype=np.float32
    )


def change_speed(audio: FloatArray, factor: float, sr: int = SAMPLING_RATE) -> FloatArray:
    """Kaldi-style speed perturbation: resampling changes tempo and pitch together."""
    return np.asarray(soxr.resample(audio, sr * factor, sr, quality="HQ"), dtype=np.float32)


class AugmentConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    probability: float = Field(default=0.5, ge=0, le=1)
    noise: float = Field(default=0.6, ge=0, le=1)
    snr_db: tuple[float, float] = (0.0, 20.0)
    phone: float = Field(default=0.2, ge=0, le=1)
    codec: float = Field(default=0.2, ge=0, le=1)
    codec_bitrates_kbps: tuple[int, ...] = (12, 16, 24, 32)
    gain: float = Field(default=0.5, ge=0, le=1)
    gain_db: tuple[float, float] = (-6.0, 6.0)
    speed: float = Field(default=0.3, ge=0, le=1)
    speed_factors: tuple[float, ...] = (0.9, 1.1)
    # Whisper sees at most 30 s; slowing a long clip past that would cut speech its label keeps.
    max_seconds: float = Field(default=30.0, gt=0)


@dataclass
class Augmenter:
    """With probability `probability`, degrade a sample with one or more transforms.

    Each transform fires independently; if none fires on an augmented sample, one is
    forced so that `probability` really is the fraction of degraded samples.
    """

    config: AugmentConfig
    noise_bank: NoiseBank | None = None
    rng: np.random.Generator = field(default_factory=np.random.default_rng)

    def _transforms(self) -> list[str]:
        cfg = self.config
        weights = {
            "noise": cfg.noise if self.noise_bank is not None else 0.0,
            "phone": cfg.phone,
            "codec": cfg.codec,
            "gain": cfg.gain,
            "speed": cfg.speed,
        }
        chosen = [name for name, p in weights.items() if self.rng.random() < p]
        if not chosen:
            names = [n for n, p in weights.items() if p > 0]
            probs = np.array([weights[n] for n in names]) / sum(weights[n] for n in names)
            chosen = [str(self.rng.choice(names, p=probs))]
        return chosen

    def __call__(self, audio: FloatArray) -> FloatArray:
        cfg = self.config
        if len(audio) == 0 or self.rng.random() >= cfg.probability:
            return audio
        out = audio
        for name in self._transforms():
            if name == "speed":
                factor = float(self.rng.choice(cfg.speed_factors))
                if len(out) / factor <= cfg.max_seconds * SAMPLING_RATE:
                    out = change_speed(out, factor)
            elif name == "noise" and self.noise_bank is not None:
                clip = self.noise_bank.clip(int(self.rng.integers(len(self.noise_bank.files))))
                out = mix_at_snr(out, clip, float(self.rng.uniform(*cfg.snr_db)), self.rng)
            elif name == "phone":
                out = telephone_channel(out)
            elif name == "codec":
                codec: Codec = "mp3" if self.rng.random() < 0.5 else "opus"
                out = codec_roundtrip(out, codec, int(self.rng.choice(cfg.codec_bitrates_kbps)))
            elif name == "gain":
                out = change_gain(out, float(self.rng.uniform(*cfg.gain_db)))
        return out

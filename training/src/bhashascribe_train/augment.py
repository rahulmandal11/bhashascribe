"""Signal-level degradations used both for training augmentation and robustness tests.

Evaluation imports the same primitives so "phone channel" or "10 dB SNR" mean
exactly the same thing in training and in the benchmark.
"""

import numpy as np
import numpy.typing as npt
import soxr
from scipy.signal import butter, sosfiltfilt

from bhashascribe_train.data.schema import SAMPLING_RATE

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

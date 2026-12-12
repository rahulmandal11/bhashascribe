"""Shared synthetic-data helpers for the training tests."""

import io

import numpy as np
import soundfile as sf


def wav_bytes(seconds: float, sr: int = 8000, channels: int = 1) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    tone = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    data = np.stack([tone] * channels, axis=1) if channels > 1 else tone
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()

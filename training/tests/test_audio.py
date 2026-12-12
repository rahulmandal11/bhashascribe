from pathlib import Path

import numpy as np
import pytest

from bhashascribe_train.data.audio import AudioDecodeError, decode_audio
from tests.helpers import wav_bytes


def test_resamples_to_16k_mono() -> None:
    audio = decode_audio(wav_bytes(2.0, sr=8000, channels=2), None)
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    assert abs(len(audio) - 32_000) <= 2


def test_reads_from_path(tmp_path: Path) -> None:
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes(1.0, sr=16_000))
    assert len(decode_audio(None, str(path))) == 16_000


def test_bytes_take_precedence_over_path() -> None:
    audio = decode_audio(wav_bytes(1.0, sr=16_000), "does-not-exist.wav")
    assert len(audio) == 16_000


def test_missing_audio_raises() -> None:
    with pytest.raises(AudioDecodeError):
        decode_audio(None, None)


def _m4a_bytes(seconds: float, sr: int = 22_050) -> bytes:
    import io

    import av

    buf = io.BytesIO()
    samples = 0.2 * np.sin(np.linspace(0, 440 * 2 * np.pi * seconds, int(sr * seconds)))
    with av.open(buf, mode="w", format="mp4") as out:
        stream = out.add_stream("aac", rate=sr, layout="mono")
        frame = av.AudioFrame.from_ndarray(
            samples.astype(np.float32).reshape(1, -1), format="flt", layout="mono"
        )
        frame.sample_rate = sr
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def test_decodes_aac_m4a_without_system_ffmpeg() -> None:
    audio = decode_audio(_m4a_bytes(1.0), None)
    # AAC adds encoder priming/padding, so allow a few frames of slack.
    assert abs(len(audio) - 16_000) < 2_048
    assert np.abs(audio).max() > 0.05


def test_garbage_bytes_raise_decode_error() -> None:
    with pytest.raises(AudioDecodeError):
        decode_audio(b"not audio at all" * 100, None)

import io

import av
import numpy as np
import numpy.typing as npt
import soundfile as sf
import soxr

from bhashascribe_train.data.schema import SAMPLING_RATE

FloatArray = npt.NDArray[np.float32]


class AudioDecodeError(RuntimeError):
    pass


def _read_soundfile(source: bytes | str) -> tuple[FloatArray, int]:
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    data, sr = sf.read(handle, dtype="float32", always_2d=True)
    return data.mean(axis=1), int(sr)


def _samples(frame: av.AudioFrame) -> FloatArray:
    return np.asarray(frame.to_ndarray(), dtype=np.float32).reshape(-1)


def _read_av(source: bytes | str, target_sr: int) -> FloatArray:
    # libsndfile cannot read AAC (.m4a), which Kathbath and browser uploads use;
    # PyAV ships its own FFmpeg build, so no system binary is needed.
    handle = io.BytesIO(source) if isinstance(source, bytes) else source
    resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)
    chunks: list[FloatArray] = []
    try:
        with av.open(handle, mode="r") as container:
            for frame in container.decode(audio=0):
                chunks += [_samples(f) for f in resampler.resample(frame)]
            chunks += [_samples(f) for f in resampler.resample(None)]
    except (av.FFmpegError, IndexError) as err:
        raise AudioDecodeError(f"could not decode audio: {err}") from err
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def decode_audio(
    data: bytes | None, path: str | None, target_sr: int = SAMPLING_RATE
) -> FloatArray:
    """Decode to mono float32 at `target_sr`, preferring in-memory bytes over the path."""
    source: bytes | str | None = data if data else path
    if source is None:
        raise AudioDecodeError("sample has neither audio bytes nor a path")
    try:
        audio, sr = _read_soundfile(source)
    except sf.LibsndfileError:
        return _read_av(source, target_sr)
    if sr != target_sr:
        audio = soxr.resample(audio, sr, target_sr, quality="HQ").astype(np.float32)
    return audio

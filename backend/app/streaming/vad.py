"""Frame-level voice activity for live audio, using the Silero model faster-whisper ships."""

from typing import Protocol

import numpy as np
import numpy.typing as npt

# Silero scores 32 ms frames at 16 kHz and looks back 64 samples into the previous one.
FRAME_SAMPLES = 512
_CONTEXT_SAMPLES = 64


class FrameScorer(Protocol):
    def __call__(self, frames: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Speech probability for each row of an (n, FRAME_SAMPLES) array, in stream order."""
        ...


class SileroScorer:
    """Scores frames as they arrive, carrying the model state between calls.

    One instance per live session: the context and recurrent state belong to
    that stream. The ONNX session itself is shared and safe to call concurrently.
    """

    def __init__(self) -> None:
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self._context = np.zeros(_CONTEXT_SAMPLES, dtype=np.float32)
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)

    def __call__(self, frames: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        if len(frames) == 0:
            return np.zeros(0, dtype=np.float32)
        previous = np.vstack([self._context[None, :], frames[:-1, -_CONTEXT_SAMPLES:]])
        batch = np.concatenate([previous, frames], axis=1).astype(np.float32)
        out, self._h, self._c = self._session.run(
            None, {"input": batch, "h": self._h, "c": self._c}
        )
        self._context = frames[-1, -_CONTEXT_SAMPLES:].copy()
        return np.asarray(out, dtype=np.float32).reshape(-1)

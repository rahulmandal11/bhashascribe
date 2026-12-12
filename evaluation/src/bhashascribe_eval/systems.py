"""ASR systems under evaluation, all run through faster-whisper (CTranslate2).

Using one inference engine for every system keeps the comparison about the
model weights, not about decoding implementations.
"""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

Task = Literal["transcribe", "translate"]

SYSTEMS: dict[str, str] = {
    "whisper-small": "Systran/faster-whisper-small",
    "whisper-large-v3": "Systran/faster-whisper-large-v3",
}


def _register_cuda_dlls() -> None:
    # On Windows the cuBLAS/cuDNN wheels ship DLLs under site-packages/nvidia/*/bin,
    # which CTranslate2 only finds if they are added to the DLL search path.
    if sys.platform != "win32":
        return
    nvidia = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for bin_dir in nvidia.glob("*/bin"):
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


def cuda_available() -> bool:
    _register_cuda_dlls()
    import ctranslate2

    return bool(ctranslate2.get_cuda_device_count() > 0)


@dataclass(frozen=True)
class Transcription:
    text: str
    language: str
    language_probability: float


class WhisperSystem:
    def __init__(
        self,
        name: str,
        model: str | None = None,
        *,
        device: str = "auto",
        compute_type: str | None = None,
        beam_size: int = 5,
        cpu_threads: int = 0,
    ) -> None:
        _register_cuda_dlls()
        from faster_whisper import WhisperModel

        if device == "auto":
            device = "cuda" if cuda_available() else "cpu"
        if compute_type is None:
            compute_type = "float16" if device == "cuda" else "int8"
        self.name = name
        self.model_id = model or SYSTEMS[name]
        self.device = device
        self.compute_type = compute_type
        self.beam_size = beam_size
        self._model = WhisperModel(
            self.model_id, device=device, compute_type=compute_type, cpu_threads=cpu_threads
        )

    def transcribe(
        self, audio: npt.NDArray[np.float32], *, language: str | None, task: Task = "transcribe"
    ) -> Transcription:
        segments, info = self._model.transcribe(
            audio,
            language=language,
            task=task,
            beam_size=self.beam_size,
            temperature=0.0,
            without_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return Transcription(text, info.language, float(info.language_probability))

    def language_probabilities(self, audio: npt.NDArray[np.float32]) -> dict[str, float]:
        """Whisper's language-ID distribution over its whole vocabulary of languages."""
        _, _, all_probs = self._model.detect_language(audio)
        return {lang: float(p) for lang, p in all_probs}

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.model_id,
            "device": self.device,
            "compute_type": self.compute_type,
            "beam_size": self.beam_size,
            "engine": "faster-whisper",
        }

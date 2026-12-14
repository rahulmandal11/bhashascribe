"""Efficiency (section 6.6): real-time factor, model size and peak memory.

RTF = processing time / audio duration on a fixed ~30 s clip built from FLEURS
test audio. Measured for every available device so CPU (what the free Space
runs on) and GPU numbers are both reported.
"""

import os
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import psutil

from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.eval_sets import iter_utterances
from bhashascribe_eval.systems import WhisperSystem, cuda_available
from bhashascribe_train.data.schema import SAMPLING_RATE


class PeakMemory:
    """Samples this process's resident memory on a background thread."""

    def __init__(self, interval: float = 0.05) -> None:
        self._proc = psutil.Process(os.getpid())
        self._interval = interval
        self._stop = threading.Event()
        self.peak = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, self._proc.memory_info().rss)
            time.sleep(self._interval)

    def __enter__(self) -> "PeakMemory":
        self.peak = self._proc.memory_info().rss
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()


def build_clip(ctx: EvalContext, seconds: float) -> npt.NDArray[np.float32]:
    pieces, total = [], 0
    for lang in ctx.config.languages:
        for utt in iter_utterances(ctx.test_set("fleurs_test", lang, 20)):
            pieces.append(utt.audio)
            total += len(utt.audio)
            if total >= seconds * SAMPLING_RATE:
                return np.concatenate(pieces)[: int(seconds * SAMPLING_RATE)]
    return np.concatenate(pieces)


def model_size_mb(model_id: str) -> float | None:
    from faster_whisper.utils import download_model

    # A local export is used in place; anything else is a Hub repo id.
    path = Path(model_id) if Path(model_id).is_dir() else Path(download_model(model_id))
    files = [p for p in path.rglob("*") if p.is_file()]
    return round(sum(p.stat().st_size for p in files) / 2**20, 1) if files else None


def measure(
    system: str,
    model_id: str,
    device: str,
    compute_type: str,
    clip: npt.NDArray[np.float32],
    *,
    repeats: int,
    beam_size: int,
) -> dict[str, Any]:
    with PeakMemory() as mem:
        model = WhisperSystem(
            system, model_id, device=device, compute_type=compute_type, beam_size=beam_size
        )
        model.transcribe(clip[: SAMPLING_RATE * 5], language="hi")  # warm-up
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            model.transcribe(clip, language="hi")
            timings.append(time.perf_counter() - start)
    seconds = len(clip) / SAMPLING_RATE
    del model
    return {
        "device": device,
        "compute_type": compute_type,
        "threads": os.cpu_count() if device == "cpu" else None,
        "audio_seconds": round(seconds, 2),
        "latency_p50_s": round(float(np.percentile(timings, 50)), 3),
        "latency_max_s": round(max(timings), 3),
        "rtf": round(float(np.median(timings)) / seconds, 4),
        "peak_rss_mb": round(mem.peak / 2**20, 1),
    }


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config
    clip = build_clip(ctx, cfg.latency.clip_seconds)
    targets = [("cpu", "int8")] + ([("cuda", "float16")] if cuda_available() else [])
    out: dict[str, Any] = {"meta": ctx.meta(), "systems": {}}
    for system in cfg.latency.systems:
        if system not in cfg.systems:
            continue
        model_id = cfg.systems[system].model
        out["systems"][system] = {
            "model_size_mb": model_size_mb(model_id),
            "runs": [
                measure(
                    system,
                    model_id,
                    device,
                    ct,
                    clip,
                    repeats=cfg.latency.repeats,
                    beam_size=cfg.beam_size,
                )
                for device, ct in targets
            ],
        }
    out["pending"] = {
        "pytorch_fp32_cpu": "measured once the PyTorch training stack is installed (Phase 6)",
        "api_latency": "p50/p95 through the deployed API (Phase 10)",
    }
    return out

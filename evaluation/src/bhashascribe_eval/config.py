from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from bhashascribe_eval.eval_sets import TEST_SETS, TestSetName
from bhashascribe_train.languages import LANGUAGE_CODES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SystemSpec(_Strict):
    model: str
    compute_type: str | None = None
    # Upper bound on utterances per (test set, language) for this system, e.g. to
    # run an expensive reference model on a subset.
    max_samples: int | None = Field(default=None, gt=0)


class SuiteLimits(_Strict):
    max_samples: int | None = Field(default=None, gt=0)


class NoiseConfig(_Strict):
    systems: tuple[str, ...] = ("whisper-small",)
    snrs: tuple[float, ...] = (20, 10, 5, 0)
    phone: bool = True
    max_samples: int | None = Field(default=200, gt=0)


class LatencyConfig(_Strict):
    systems: tuple[str, ...] = ("whisper-small",)
    clip_seconds: float = 30.0
    repeats: int = Field(default=3, gt=0)


class StreamingConfig(_Strict):
    url: str = "ws://127.0.0.1:7860/api/v1/stream"
    clips_per_language: int = Field(default=10, gt=0)
    chunk_ms: int = Field(default=250, gt=0)
    tail_sec: float = 1.5
    # Real-time pace for latency numbers; faster than real time only checks accuracy.
    realtime: bool = True
    capacity_levels: tuple[int, ...] = (1, 2, 3)
    capacity_clips: int = Field(default=1, gt=0)
    latency_budget_sec: float = 3.0
    server_note: str = ""


class EvalConfig(_Strict):
    data_root: Path = Path("../data")
    cache_dir: Path = Path("../data/eval_cache")
    device: str = "auto"
    beam_size: int = 5
    seed: int = 1234
    languages: tuple[str, ...] = LANGUAGE_CODES
    test_sets: tuple[TestSetName, ...] = TEST_SETS
    # Utterances cached per (test set, language); suites draw prefixes of this
    # fixed-seed sample so every system and suite shares the same utterances.
    max_samples_per_set: int | None = Field(default=500, gt=0)
    systems: dict[str, SystemSpec] = {
        "whisper-small": SystemSpec(model="Systran/faster-whisper-small"),
    }
    baseline: str = "whisper-small"
    candidate: str | None = None
    asr: SuiteLimits = SuiteLimits()
    lid: SuiteLimits = SuiteLimits()
    translation: SuiteLimits = SuiteLimits()
    noise: NoiseConfig = NoiseConfig()
    latency: LatencyConfig = LatencyConfig()
    streaming: StreamingConfig = StreamingConfig()

    def limit(self, suite_limit: int | None, system: str) -> int | None:
        caps = [
            c
            for c in (suite_limit, self.systems[system].max_samples, self.max_samples_per_set)
            if c is not None
        ]
        return min(caps) if caps else None


def load_config(path: Path) -> EvalConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return EvalConfig.model_validate(raw.get("eval", raw))

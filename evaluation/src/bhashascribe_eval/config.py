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

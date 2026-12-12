"""MUSAN noise clips with a fixed train/test split.

Clips are assigned by a stable hash of their file name; evaluation only ever
uses the test portion, so robustness numbers are never measured on noise the
model was augmented with.
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
from huggingface_hub import snapshot_download

from bhashascribe_train.data.audio import decode_audio
from bhashascribe_train.data.translation import stable_fraction

MUSAN_NOISE_REPO = "bilguun/musan-noise"
TEST_FRACTION = 0.2
_SPLIT_SEED = 7


def is_test_clip(path: Path) -> bool:
    return stable_fraction(path.name, _SPLIT_SEED) < TEST_FRACTION


def download_musan_noise() -> Path:
    return Path(
        snapshot_download(MUSAN_NOISE_REPO, repo_type="dataset", allow_patterns=["noise/**/*.wav"])
    )


@dataclass
class NoiseBank:
    root: Path
    split: str = "test"

    @cached_property
    def files(self) -> list[Path]:
        wavs = sorted(self.root.rglob("*.wav"))
        chosen = [p for p in wavs if is_test_clip(p) == (self.split == "test")]
        if not chosen:
            raise FileNotFoundError(f"no MUSAN {self.split} noise clips under {self.root}")
        return chosen

    def clip(self, index: int) -> npt.NDArray[np.float32]:
        return _load(self.files[index % len(self.files)])

    def pick(self, key: str) -> npt.NDArray[np.float32]:
        """Deterministic clip per key, so the same utterance always gets the same noise."""
        return self.clip(int(stable_fraction(key, _SPLIT_SEED) * len(self.files)))


# Training draws clips repeatedly; keep recently used ones decoded.
@lru_cache(maxsize=256)
def _load(path: Path) -> npt.NDArray[np.float32]:
    return decode_audio(None, str(path))

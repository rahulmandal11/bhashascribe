"""Evaluation test sets, decoded once to 16 kHz and cached on disk.

Every suite and every system reads the same cached arrays, so a test set is
downloaded and decoded exactly once regardless of how many runs follow.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from datasets import Dataset, Features, List, Value, load_from_disk

from bhashascribe_train.data import fleurs, kathbath
from bhashascribe_train.data.audio import AudioDecodeError, decode_audio
from bhashascribe_train.data.schema import RAW_FEATURES, SAMPLING_RATE

log = logging.getLogger(__name__)

TestSetName = Literal["fleurs_test", "kathbath_clean", "kathbath_noisy"]
TEST_SETS: tuple[TestSetName, ...] = ("fleurs_test", "kathbath_clean", "kathbath_noisy")

CACHE_FEATURES = Features(
    {
        "id": Value("string"),
        "group_id": Value("string"),
        "language": Value("string"),
        "text": Value("string"),
        "speaker_id": Value("string"),
        "gender": Value("string"),
        "duration": Value("float32"),
        "audio": List(Value("float32")),
    }
)


@dataclass(frozen=True)
class Utterance:
    id: str
    group_id: str
    language: str
    text: str
    speaker_id: str
    gender: str
    duration: float
    audio: npt.NDArray[np.float32]


def _raw(name: TestSetName, language: str, data_root: Path) -> Dataset:
    if name == "fleurs_test":
        ds = fleurs.load_fleurs(language, "test", streaming=False)
        assert isinstance(ds, Dataset)
        return ds
    variant: kathbath.TestVariant = "clean" if name == "kathbath_clean" else "noisy"
    return kathbath.load_test_set(data_root, language, variant)


def _subset(ds: Dataset, max_samples: int | None, seed: int) -> Dataset:
    if max_samples is None or max_samples >= len(ds):
        return ds
    # Fixed-seed sample so every system is scored on the same utterances.
    return ds.shuffle(seed=seed).select(range(max_samples))


def _decode_rows(ds: Dataset) -> Iterator[dict[str, object]]:
    for row in ds:
        try:
            audio = decode_audio(row["audio_bytes"], row["audio_path"], SAMPLING_RATE)
        except AudioDecodeError as err:
            log.warning("skipping %s: %s", row["id"], err)
            continue
        yield {
            "id": row["id"],
            "group_id": row["group_id"],
            "language": row["language"],
            "text": row["text"],
            "speaker_id": row["speaker_id"],
            "gender": row["gender"],
            "duration": len(audio) / SAMPLING_RATE,
            "audio": audio,
        }


def cache_path(cache_dir: Path, name: str, language: str, max_samples: int | None) -> Path:
    return cache_dir / name / f"{language}-{max_samples or 'all'}"


def load_test_set(
    name: TestSetName,
    language: str,
    *,
    data_root: Path,
    cache_dir: Path,
    max_samples: int | None = None,
    seed: int = 1234,
) -> Dataset:
    path = cache_path(cache_dir, name, language, max_samples)
    if (path / "dataset_info.json").exists():
        return load_from_disk(str(path))
    raw = _subset(_raw(name, language, data_root).cast(RAW_FEATURES), max_samples, seed)
    ds = Dataset.from_generator(
        _decode_rows, gen_kwargs={"ds": raw}, features=CACHE_FEATURES, keep_in_memory=False
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(path))
    log.info("cached %s/%s: %d utterances at %s", name, language, len(ds), path)
    return load_from_disk(str(path))


def iter_utterances(ds: Dataset) -> Iterator[Utterance]:
    for row in ds.with_format("numpy", columns=["audio"], output_all_columns=True):
        yield Utterance(
            id=row["id"],
            group_id=row["group_id"],
            language=row["language"],
            text=row["text"],
            speaker_id=row["speaker_id"],
            gender=row["gender"],
            duration=float(row["duration"]),
            audio=np.asarray(row["audio"], dtype=np.float32),
        )

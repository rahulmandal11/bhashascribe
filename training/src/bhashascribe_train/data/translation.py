"""Translation-retention samples.

Fine-tuning only on transcription makes Whisper forget its speech->English
translation task. A slice of FLEURS training audio is duplicated with
`task=translate` and the English sentence of the same FLEURS id as target.
"""

import hashlib
from collections.abc import Mapping
from typing import Any

from bhashascribe_train.data.schema import PARQUET_READ_ROWS, RAW_FEATURES, AnyDataset


def stable_fraction(key: str, seed: int) -> float:
    """Deterministic value in [0, 1) per key; unlike hash() it is stable across processes."""
    digest = hashlib.blake2b(f"{seed}:{key}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") / 2**64


def _expand_batch(
    batch: dict[str, list[Any]], english: Mapping[str, str], fraction: float, seed: int
) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {name: [] for name in batch}
    for i in range(len(batch["id"])):
        row = {name: values[i] for name, values in batch.items()}
        for name, value in row.items():
            out[name].append(value)
        target = english.get(row["group_id"])
        if target and row["task"] == "transcribe" and stable_fraction(row["id"], seed) < fraction:
            translated = {**row, "id": f"{row['id']}:translate", "task": "translate"}
            translated["text"] = target
            for name, value in translated.items():
                out[name].append(value)
    return out


def add_translation_samples(
    ds: AnyDataset, english: Mapping[str, str], *, fraction: float, seed: int
) -> AnyDataset:
    """Emit a translate copy right after each selected transcribe sample.

    Keeping the copy adjacent (rather than appending a block at the end) lets a
    streaming shuffle buffer mix both tasks evenly.
    """
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}")
    return ds.map(
        _expand_batch,
        batched=True,
        # The default 1000-row batch holds ~750 MB of raw FLEURS audio per stream.
        batch_size=PARQUET_READ_ROWS,
        fn_kwargs={"english": english, "fraction": fraction, "seed": seed},
        features=RAW_FEATURES,
    )

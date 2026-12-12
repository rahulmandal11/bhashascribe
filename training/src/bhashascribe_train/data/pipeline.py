"""Turn raw source datasets into decoded, filtered, labelled training streams."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from bhashascribe_train.data.audio import AudioDecodeError, decode_audio
from bhashascribe_train.data.filters import FilterConfig, keep_duration, keep_labels, keep_text
from bhashascribe_train.data.labels import TokenizerLike, encode_labels
from bhashascribe_train.data.mixing import interleave_by_size
from bhashascribe_train.data.schema import (
    DECODED_FEATURES,
    LABELLED_FEATURES,
    SAMPLING_RATE,
    AnyDataset,
)
from bhashascribe_train.data.translation import add_translation_samples

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceStream:
    """A raw dataset for one (language, source) plus its expected number of rows."""

    dataset: AnyDataset
    size: int


def _decode_row(row: dict[str, Any]) -> dict[str, Any]:
    try:
        audio = decode_audio(row["audio_bytes"], row["audio_path"], SAMPLING_RATE)
    except (AudioDecodeError, RuntimeError, ValueError) as err:
        # One unreadable file must not kill a multi-hour run; the duration filter drops it.
        log.warning("skipping %s/%s: %s", row["source"], row["id"], err)
        audio = np.zeros(0, dtype=np.float32)
    return {"audio": audio, "duration": len(audio) / SAMPLING_RATE}


def decode(ds: AnyDataset) -> AnyDataset:
    return ds.map(
        _decode_row, remove_columns=["audio_bytes", "audio_path"], features=DECODED_FEATURES
    )


def _label_row(row: dict[str, Any], tokenizer: TokenizerLike) -> dict[str, Any]:
    return {"labels": encode_labels(tokenizer, row["text"], row["language"], row["task"])}


def process(ds: AnyDataset, tokenizer: TokenizerLike, filters: FilterConfig) -> AnyDataset:
    """Text filter -> decode/resample -> duration filter -> labels -> label-length filter.

    The text filter runs first because it is cheap and avoids decoding audio
    that would be thrown away.
    """
    ds = ds.filter(lambda r: keep_text(r["text"], r["language"], r["task"], filters))
    ds = decode(ds)
    ds = ds.filter(lambda r: keep_duration(r["duration"], filters))
    ds = ds.map(_label_row, fn_kwargs={"tokenizer": tokenizer}, features=LABELLED_FEATURES)
    return ds.filter(lambda r: keep_labels(r["labels"], filters))


def with_translation(
    stream: SourceStream, english: Mapping[str, str], *, fraction: float, seed: int
) -> SourceStream:
    ds = add_translation_samples(stream.dataset, english, fraction=fraction, seed=seed)
    return SourceStream(ds, round(stream.size * (1 + fraction)))


def mix(
    streams: Mapping[str, Mapping[str, SourceStream]], *, language_alpha: float, seed: int
) -> tuple[AnyDataset, dict[str, int]]:
    """Two-level mix: sources within a language by size, then languages with `language_alpha`.

    Returns the mixed raw dataset and the per-language sizes used for sampling.
    """
    per_language: dict[str, AnyDataset] = {}
    sizes: dict[str, int] = {}
    for language, sources in streams.items():
        if not sources:
            continue
        per_language[language] = interleave_by_size(
            {name: s.dataset for name, s in sources.items()},
            {name: s.size for name, s in sources.items()},
            alpha=1.0,
            seed=seed,
        )
        sizes[language] = sum(s.size for s in sources.values())
    mixed = interleave_by_size(per_language, sizes, alpha=language_alpha, seed=seed)
    return mixed, sizes

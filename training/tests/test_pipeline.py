from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from datasets import Dataset

from bhashascribe_train.data.filters import FilterConfig
from bhashascribe_train.data.pipeline import SourceStream, mix, process, with_translation
from bhashascribe_train.data.schema import LABELLED_FEATURES, RAW_FEATURES
from tests.conftest import SPECIAL_IDS, FakeTokenizer

Row = dict[str, Any]


def _source(make_row: Callable[..., Row], language: str, source: str, n: int) -> SourceStream:
    rows = [make_row(i, language=language, source=source, seconds=1.5) for i in range(n)]
    return SourceStream(Dataset.from_list(rows, features=RAW_FEATURES), n)


def test_process_decodes_filters_and_labels(
    make_row: Callable[..., Row], tokenizer: FakeTokenizer
) -> None:
    rows = [
        make_row(0),
        make_row(1, seconds=0.3),  # too short
        make_row(2, text="hello world"),  # wrong script
        make_row(3, text="   "),  # empty
    ]
    ds = process(Dataset.from_list(rows, features=RAW_FEATURES), tokenizer, FilterConfig())
    assert ds.features == LABELLED_FEATURES
    assert ds["id"] == ["fleurs-hi-0"]
    row = ds[0]
    assert len(row["audio"]) == 32_000
    assert row["duration"] == pytest.approx(2.0)
    assert row["labels"][1] == SPECIAL_IDS["<|hi|>"]


def test_label_length_filter(make_row: Callable[..., Row], tokenizer: FakeTokenizer) -> None:
    rows = [make_row(0, text="क" * 500)]
    ds = process(Dataset.from_list(rows, features=RAW_FEATURES), tokenizer, FilterConfig())
    assert len(ds) == 0


def test_undecodable_audio_is_dropped(
    make_row: Callable[..., Row], tokenizer: FakeTokenizer
) -> None:
    bad = {**make_row(0), "audio_bytes": None, "audio_path": None}
    ds = process(Dataset.from_list([bad], features=RAW_FEATURES), tokenizer, FilterConfig())
    assert len(ds) == 0


def test_end_to_end_mix(make_row: Callable[..., Row], tokenizer: FakeTokenizer) -> None:
    english = {str(i): f"sentence {i}" for i in range(40)}
    streams = {
        "hi": {
            "fleurs": with_translation(
                _source(make_row, "hi", "fleurs", 40), english, fraction=0.5, seed=0
            ),
            "kathbath": _source(make_row, "hi", "kathbath", 40),
        },
        "ta": {"fleurs": _source(make_row, "ta", "fleurs", 10)},
    }
    mixed, sizes = mix(streams, language_alpha=0.7, seed=0)
    assert sizes == {"hi": 100, "ta": 10}

    ds = process(mixed, tokenizer, FilterConfig())
    counts = Counter((r["language"], r["source"], r["task"]) for r in ds)
    assert counts[("hi", "fleurs", "translate")] > 0
    assert counts[("hi", "kathbath", "transcribe")] > 0
    assert counts[("ta", "fleurs", "transcribe")] > 0
    for row in ds:
        if row["task"] == "translate":
            assert row["labels"][2] == SPECIAL_IDS["<|translate|>"]


def test_mix_streaming(make_row: Callable[..., Row], tokenizer: FakeTokenizer) -> None:
    def stream(language: str) -> SourceStream:
        s = _source(make_row, language, "fleurs", 10)
        return SourceStream(s.dataset.to_iterable_dataset(), s.size)

    mixed, _ = mix(
        {"hi": {"fleurs": stream("hi")}, "bn": {"fleurs": stream("bn")}},
        language_alpha=0.7,
        seed=0,
    )
    rows = list(process(mixed, tokenizer, FilterConfig()).take(8))
    assert {r["language"] for r in rows} == {"hi", "bn"}
    assert all(r["labels"] for r in rows)

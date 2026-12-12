from collections.abc import Callable
from typing import Any

import pytest
from datasets import Dataset

from bhashascribe_train.data.schema import RAW_FEATURES
from bhashascribe_train.data.translation import add_translation_samples, stable_fraction

Row = dict[str, Any]


def _dataset(make_row: Callable[..., Row], n: int) -> Dataset:
    return Dataset.from_list([make_row(i, seconds=0.1) for i in range(n)], features=RAW_FEATURES)


def test_stable_fraction_is_deterministic_and_uniform() -> None:
    values = [stable_fraction(str(i), seed=1) for i in range(5000)]
    assert values == [stable_fraction(str(i), seed=1) for i in range(5000)]
    assert 0.17 < sum(v < 0.2 for v in values) / len(values) < 0.23
    assert stable_fraction("x", seed=1) != stable_fraction("x", seed=2)


def test_adds_translate_copies_after_their_source(make_row: Callable[..., Row]) -> None:
    english = {str(i): f"sentence {i}" for i in range(400)}
    out = add_translation_samples(_dataset(make_row, 400), english, fraction=0.2, seed=0)

    translated = [r for r in out if r["task"] == "translate"]
    assert 50 < len(translated) < 110
    assert len(out) == 400 + len(translated)
    for i, row in enumerate(out):
        if row["task"] == "translate":
            source = out[i - 1]
            assert row["id"] == f"{source['id']}:translate"
            assert row["text"] == english[row["group_id"]]
            assert row["audio_bytes"] == source["audio_bytes"]


def test_skips_rows_without_english(make_row: Callable[..., Row]) -> None:
    out = add_translation_samples(_dataset(make_row, 50), {}, fraction=1.0, seed=0)
    assert all(r["task"] == "transcribe" for r in out)


def test_fraction_zero_is_identity(make_row: Callable[..., Row]) -> None:
    english = {str(i): "x" for i in range(20)}
    assert len(add_translation_samples(_dataset(make_row, 20), english, fraction=0.0, seed=0)) == 20


def test_works_on_streams(make_row: Callable[..., Row]) -> None:
    english = {str(i): "x" for i in range(30)}
    stream = _dataset(make_row, 30).to_iterable_dataset()
    out = list(add_translation_samples(stream, english, fraction=1.0, seed=0))
    assert len(out) == 60


def test_rejects_bad_fraction(make_row: Callable[..., Row]) -> None:
    with pytest.raises(ValueError):
        add_translation_samples(_dataset(make_row, 1), {}, fraction=1.5, seed=0)

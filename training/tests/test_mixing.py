from collections import Counter

import pytest
from datasets import Dataset

from bhashascribe_train.data.mixing import interleave_by_size, sampling_probabilities

SIZES = {"hi": 8000, "bn": 2000, "ta": 500}


def test_probabilities_sum_to_one() -> None:
    assert sum(sampling_probabilities(SIZES, 0.7).values()) == pytest.approx(1.0)


def test_alpha_one_is_proportional() -> None:
    probs = sampling_probabilities(SIZES, 1.0)
    assert probs["hi"] == pytest.approx(8000 / 10_500)


def test_alpha_zero_is_uniform() -> None:
    assert list(sampling_probabilities(SIZES, 0.0).values()) == pytest.approx([1 / 3] * 3)


def test_smaller_alpha_flattens_distribution() -> None:
    flat, sharp = sampling_probabilities(SIZES, 0.3), sampling_probabilities(SIZES, 0.7)
    assert flat["ta"] > sharp["ta"] > sampling_probabilities(SIZES, 1.0)["ta"]
    assert flat["hi"] < sharp["hi"]


@pytest.mark.parametrize("sizes", [{}, {"hi": 0}, {"hi": -1}])
def test_invalid_sizes(sizes: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        sampling_probabilities(sizes, 0.7)


def _lang_ds(lang: str, n: int) -> Dataset:
    return Dataset.from_dict({"language": [lang] * n, "i": list(range(n))})


def test_interleave_follows_probabilities() -> None:
    datasets = {"hi": _lang_ds("hi", 800), "ta": _lang_ds("ta", 200)}
    mixed = interleave_by_size(datasets, {"hi": 800, "ta": 200}, alpha=0.0, seed=0)
    counts = Counter(mixed.select(range(1000))["language"])
    assert 400 < counts["ta"] < 600


def test_interleave_streams() -> None:
    datasets = {k: _lang_ds(k, 50).to_iterable_dataset() for k in ("hi", "bn")}
    mixed = interleave_by_size(datasets, {"hi": 50, "bn": 50}, alpha=0.7, seed=0)
    assert {row["language"] for row in mixed.take(40)} == {"hi", "bn"}


def test_interleave_rejects_mismatched_keys() -> None:
    with pytest.raises(ValueError, match="do not match"):
        interleave_by_size({"hi": _lang_ds("hi", 1)}, {"bn": 1}, alpha=1.0, seed=0)


def test_single_dataset_passthrough() -> None:
    ds = _lang_ds("hi", 3)
    assert interleave_by_size({"hi": ds}, {"hi": 3}, alpha=1.0, seed=0) is ds

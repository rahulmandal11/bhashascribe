"""Size-aware interleaving of datasets (sources within a language, languages overall)."""

from collections.abc import Mapping

from datasets import interleave_datasets

from bhashascribe_train.data.schema import AnyDataset


def sampling_probabilities(sizes: Mapping[str, int], alpha: float) -> dict[str, float]:
    """p_i proportional to n_i ** alpha.

    alpha=1 samples in proportion to size, alpha=0 uniformly; values in between
    up-weight smaller languages without starving larger ones (XLM-R style).
    """
    if not sizes:
        raise ValueError("no datasets to mix")
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if any(n <= 0 for n in sizes.values()):
        raise ValueError(f"all sizes must be positive: {dict(sizes)}")
    weights = {key: n**alpha for key, n in sizes.items()}
    total = sum(weights.values())
    return {key: w / total for key, w in weights.items()}


def interleave_by_size(
    datasets: Mapping[str, AnyDataset],
    sizes: Mapping[str, int],
    *,
    alpha: float,
    seed: int,
) -> AnyDataset:
    if set(datasets) != set(sizes):
        raise ValueError(f"size keys {sorted(sizes)} do not match datasets {sorted(datasets)}")
    if len(datasets) == 1:
        return next(iter(datasets.values()))
    keys = sorted(datasets)
    probabilities = sampling_probabilities({k: sizes[k] for k in keys}, alpha)
    return interleave_datasets(
        [datasets[k] for k in keys],
        probabilities=[probabilities[k] for k in keys],
        seed=seed,
        # Cycle smaller datasets until every one has been seen once; training is
        # bounded by max_steps, not by the length of this stream.
        stopping_strategy="all_exhausted",
    )

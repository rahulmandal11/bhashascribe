"""WER/CER with Indic normalisation and bootstrap confidence intervals.

Rates are corpus-level (total edits / total reference units), not the mean of
per-utterance rates, so long utterances weigh proportionally. Confidence
intervals resample utterances with replacement.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jiwer
import numpy as np
import numpy.typing as npt

from bhashascribe_train.data.text import normalize_for_scoring

N_BOOTSTRAP = 1_000
CI_LEVEL = 0.95


@dataclass(frozen=True, slots=True)
class EditCounts:
    errors: int
    length: int


def _counts(ref: str, hyp: str, unit: str) -> EditCounts:
    ref_units = ref.split() if unit == "word" else list(ref.replace(" ", ""))
    hyp_units = hyp.split() if unit == "word" else list(hyp.replace(" ", ""))
    if not ref_units:
        return EditCounts(len(hyp_units), 0)
    if not hyp_units:
        return EditCounts(len(ref_units), len(ref_units))
    out: jiwer.WordOutput | jiwer.CharacterOutput
    if unit == "word":
        out = jiwer.process_words(ref, hyp)
    else:
        # Spaces are dropped for CER: word segmentation differences are already
        # counted by WER, and CER should isolate spelling.
        out = jiwer.process_characters(ref.replace(" ", ""), hyp.replace(" ", ""))
    return EditCounts(out.substitutions + out.deletions + out.insertions, len(ref_units))


def word_counts(ref: str, hyp: str) -> EditCounts:
    return _counts(ref, hyp, "word")


def char_counts(ref: str, hyp: str) -> EditCounts:
    return _counts(ref, hyp, "char")


def rate(errors: npt.ArrayLike, lengths: npt.ArrayLike) -> float:
    total = float(np.sum(lengths))
    return float(np.sum(errors)) / total if total else 0.0


def _resample_indices(n: int, n_boot: int, seed: int) -> npt.NDArray[np.int64]:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_ci(
    errors: npt.ArrayLike,
    lengths: npt.ArrayLike,
    *,
    n_boot: int = N_BOOTSTRAP,
    level: float = CI_LEVEL,
    seed: int = 0,
) -> tuple[float, float]:
    e, n = np.asarray(errors, dtype=np.float64), np.asarray(lengths, dtype=np.float64)
    if len(e) == 0:
        return (0.0, 0.0)
    idx = _resample_indices(len(e), n_boot, seed)
    totals = n[idx].sum(axis=1)
    rates = np.divide(e[idx].sum(axis=1), totals, out=np.zeros(n_boot), where=totals > 0)
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(rates, [tail, 100 - tail])
    return float(lo), float(hi)


def paired_bootstrap_pvalue(
    errors_base: npt.ArrayLike,
    errors_new: npt.ArrayLike,
    lengths: npt.ArrayLike,
    *,
    n_boot: int = N_BOOTSTRAP,
    seed: int = 0,
) -> float:
    """One-sided p-value that `new` is not better than `base` on the same utterances.

    Fraction of paired resamples in which the new system's rate is >= the base rate.
    """
    a, b = np.asarray(errors_base, dtype=np.float64), np.asarray(errors_new, dtype=np.float64)
    n = np.asarray(lengths, dtype=np.float64)
    if not (len(a) == len(b) == len(n)):
        raise ValueError("paired bootstrap needs aligned per-utterance arrays")
    if len(a) == 0:
        return 1.0
    idx = _resample_indices(len(a), n_boot, seed)
    totals = np.maximum(n[idx].sum(axis=1), 1.0)
    diff = b[idx].sum(axis=1) / totals - a[idx].sum(axis=1) / totals
    return float(np.mean(diff >= 0))


@dataclass(frozen=True)
class ScoredUtterance:
    ref: str
    hyp: str
    words: EditCounts
    chars: EditCounts


def score_utterances(
    refs: Sequence[str], hyps: Sequence[str], language: str
) -> list[ScoredUtterance]:
    if len(refs) != len(hyps):
        raise ValueError(f"{len(refs)} references but {len(hyps)} hypotheses")
    scored = []
    for raw_ref, raw_hyp in zip(refs, hyps, strict=True):
        ref = normalize_for_scoring(raw_ref, language)
        hyp = normalize_for_scoring(raw_hyp, language)
        scored.append(ScoredUtterance(ref, hyp, word_counts(ref, hyp), char_counts(ref, hyp)))
    return scored


def summarize(scored: Sequence[ScoredUtterance], *, seed: int = 0) -> dict[str, Any]:
    we = [s.words.errors for s in scored]
    wl = [s.words.length for s in scored]
    ce = [s.chars.errors for s in scored]
    cl = [s.chars.length for s in scored]
    return {
        "n": len(scored),
        "ref_words": int(sum(wl)),
        "wer": round(rate(we, wl), 4),
        "wer_ci": [round(x, 4) for x in bootstrap_ci(we, wl, seed=seed)],
        "cer": round(rate(ce, cl), 4),
        "cer_ci": [round(x, 4) for x in bootstrap_ci(ce, cl, seed=seed)],
    }

import pytest

from bhashascribe_eval.asr_metrics import (
    bootstrap_ci,
    char_counts,
    paired_bootstrap_pvalue,
    rate,
    score_utterances,
    summarize,
    word_counts,
)


def test_word_counts_substitution_and_deletion() -> None:
    counts = word_counts("a b c d", "a x c")
    assert (counts.errors, counts.length) == (2, 4)


def test_empty_reference_counts_insertions() -> None:
    counts = word_counts("", "a b")
    assert (counts.errors, counts.length) == (2, 0)


def test_empty_hypothesis_is_all_deletions() -> None:
    counts = word_counts("a b c", "")
    assert (counts.errors, counts.length) == (3, 3)


def test_cer_ignores_spaces() -> None:
    counts = char_counts("ab cd", "abcd")
    assert (counts.errors, counts.length) == (0, 4)


def test_rate_is_corpus_level() -> None:
    # Two utterances: 1/1 and 0/9 -> 10% corpus WER, not the 50% utterance mean.
    assert rate([1, 0], [1, 9]) == pytest.approx(0.1)
    assert rate([], []) == 0.0


def test_bootstrap_ci_brackets_point_estimate() -> None:
    errors, lengths = [1, 2, 0, 3, 1] * 20, [10, 8, 12, 9, 11] * 20
    lo, hi = bootstrap_ci(errors, lengths, seed=1)
    assert lo <= rate(errors, lengths) <= hi
    assert bootstrap_ci(errors, lengths, seed=1) == (lo, hi)


def test_paired_bootstrap_detects_clear_improvement() -> None:
    lengths = [10] * 50
    assert paired_bootstrap_pvalue([5] * 50, [1] * 50, lengths) < 0.01
    assert paired_bootstrap_pvalue([1] * 50, [5] * 50, lengths) > 0.99


def test_paired_bootstrap_requires_alignment() -> None:
    with pytest.raises(ValueError):
        paired_bootstrap_pvalue([1, 2], [1], [3, 3])


def test_scoring_normalises_both_sides() -> None:
    scored = score_utterances(["नमस्ते, दुनिया।"], ["नमस्ते दुनिया"], "hi")
    assert scored[0].words.errors == 0
    summary = summarize(scored)
    assert summary["wer"] == 0.0
    assert summary["n"] == 1
    assert summary["ref_words"] == 2


def test_score_utterances_length_mismatch() -> None:
    with pytest.raises(ValueError):
        score_utterances(["a"], [], "hi")

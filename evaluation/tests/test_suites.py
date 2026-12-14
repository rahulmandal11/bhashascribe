"""Suites that only read cached predictions, exercised without loading a model."""

import json
from pathlib import Path

import numpy as np
import pytest

from bhashascribe_eval import error_analysis, fairness, lid_eval, translation_eval
from bhashascribe_eval.asr_eval import compare, macro, score
from bhashascribe_eval.config import EvalConfig, SystemSpec
from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.eval_sets import Utterance
from bhashascribe_eval.predictions import Record, read_records, run_cached


@pytest.fixture
def ctx(tmp_path: Path) -> EvalContext:
    cfg = EvalConfig(
        data_root=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        languages=("hi",),
        test_sets=("fleurs_test",),
    )
    return EvalContext(cfg, tmp_path)


def _utt(i: int) -> Utterance:
    return Utterance(
        id=f"u{i}",
        group_id=str(i),
        language="hi",
        text="नमस्ते दुनिया",
        speaker_id="",
        gender="female",
        duration=2.0,
        audio=np.zeros(16000, dtype=np.float32),
    )


def _write(path: Path, records: list[Record]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def test_run_cached_resumes(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    calls: list[str] = []

    def predict(utt: Utterance) -> Record:
        calls.append(utt.id)
        return {"hyp": utt.text}

    first = run_cached(path, [_utt(0), _utt(1)], predict)
    second = run_cached(path, [_utt(0), _utt(1), _utt(2)], predict)
    assert calls == ["u0", "u1", "u2"]
    assert [r["id"] for r in first] == ["u0", "u1"]
    assert [r["id"] for r in second] == ["u0", "u1", "u2"]
    assert len(read_records(path)) == 3


def test_compare_pairs_by_id() -> None:
    base = [{"id": f"u{i}", "ref": "a b c d", "hyp": "x y c d"} for i in range(30)]
    new = [{"id": f"u{i}", "ref": "a b c d", "hyp": "a b c d"} for i in range(30)]
    result = compare(base, new, "hi")
    assert result["n_paired"] == 30
    assert result["significant"]


def test_macro_and_score() -> None:
    recs = [{"ref": "a b", "hyp": "a b"}, {"ref": "c d", "hyp": "c"}]
    stats = score(recs, "hi")
    assert stats["wer"] == 0.25
    assert macro({"hi": {"wer": 0.2}, "bn": {"wer": 0.4}}) == 0.3


def test_lid_summary_counts_hi_mr_confusion() -> None:
    langs = ("hi", "mr")
    recs = [
        {"language": "hi", "open": "hi", "closed": "hi", "duration": 5.0},
        {"language": "hi", "open": "mr", "closed": "mr", "duration": 2.0},
        {"language": "mr", "open": "en", "closed": "mr", "duration": 4.0},
        {"language": "mr", "open": "mr", "closed": "mr", "duration": 6.0},
    ]
    summary = lid_eval.summarize(recs, langs)
    assert summary["accuracy_open"] == 0.5
    assert summary["accuracy_closed"] == 0.75
    assert summary["hi_to_mr"] == 0.5
    assert summary["confusion"]["labels"] == ["hi", "mr", "other"]
    assert summary["confusion"]["matrix"] == [[1, 1, 0], [0, 1, 1]]
    assert summary["short"]["n"] == 1


def test_translation_corpus_scores() -> None:
    refs = ["the cat sat on the mat", "it is raining today"]
    perfect = translation_eval.corpus_scores(refs, refs)
    assert perfect["bleu"] == pytest.approx(100.0)
    assert translation_eval.corpus_scores([], [])["n"] == 0


def test_fairness_splits_by_gender(ctx: EvalContext) -> None:
    recs = [
        {"id": f"f{i}", "ref": "a b c d", "hyp": "a b c d", "gender": "female"} for i in range(10)
    ] + [{"id": f"m{i}", "ref": "a b c d", "hyp": "a b c x", "gender": "male"} for i in range(10)]
    _write(ctx.predictions_path("whisper-small", "asr", "fleurs_test-hi"), recs)
    out = fairness.run(ctx)
    hi = out["systems"]["whisper-small"]["fleurs_test"]["hi"]
    assert hi["female"]["wer"] == 0.0
    assert hi["male"]["wer"] == 0.25
    assert hi["wer_gap_female_minus_male"] == -0.25


def test_error_buckets() -> None:
    assert "numbers_dates" in error_analysis.buckets_for("साल 2020 में", "साल में", "hi")
    assert "code_mixed_english" in error_analysis.buckets_for("मेरा phone", "मेरा फोन", "hi")
    assert "deletion_heavy" in error_analysis.buckets_for("एक दो तीन चार", "एक", "hi")
    assert "wrong_script_output" in error_analysis.buckets_for("नमस्ते", "নমস্কার", "hi")
    # Chandrabindu vs anusvara: a spelling variant, not a different word.
    assert error_analysis._skeleton("माँ") == error_analysis._skeleton("मां")


def test_error_analysis_report(ctx: EvalContext) -> None:
    recs = [
        {"id": f"u{i}", "ref": "मेरा नाम राम है", "hyp": "मेरा नाम है", "gender": "male"}
        for i in range(5)
    ]
    _write(ctx.predictions_path("whisper-small", "asr", "fleurs_test-hi"), recs)
    out = error_analysis.run(ctx)
    assert out["sets"]["fleurs_test"]["hi"]["with_errors"] == 5
    report = (ctx.results_dir / "error_analysis.md").read_text(encoding="utf-8")
    assert report.startswith("# Error analysis")
    assert "| hi | 5 / 5 |" in report


def test_error_analysis_shows_the_baseline_beside_the_candidate(tmp_path: Path) -> None:
    cfg = EvalConfig(
        data_root=tmp_path / "data",
        cache_dir=tmp_path / "cache",
        languages=("hi",),
        test_sets=("fleurs_test",),
        systems={
            "whisper-small": SystemSpec(model="base"),
            "ours": SystemSpec(model="ours"),
        },
        candidate="ours",
    )
    ctx = EvalContext(cfg, tmp_path)
    ref = "मेरा नाम राम है"
    _write(
        ctx.predictions_path("whisper-small", "asr", "fleurs_test-hi"),
        [{"id": "u0", "ref": ref, "hyp": "मेरा राम"}],
    )
    _write(
        ctx.predictions_path("ours", "asr", "fleurs_test-hi"),
        [{"id": "u0", "ref": ref, "hyp": "मेरा नाम है"}],
    )
    out = error_analysis.run(ctx)
    assert out["baseline"] == "whisper-small"
    report = (ctx.results_dir / "error_analysis.md").read_text(encoding="utf-8")
    assert "  base: मेरा राम" in report
    assert "  ours: मेरा नाम है" in report


def test_model_size_of_a_local_export(tmp_path: Path) -> None:
    from bhashascribe_eval.latency_eval import model_size_mb

    (tmp_path / "model.bin").write_bytes(b"\0" * 2**20)
    (tmp_path / "config.json").write_bytes(b"\0" * 2**19)
    assert model_size_mb(str(tmp_path)) == 1.5

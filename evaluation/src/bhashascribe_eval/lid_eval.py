"""Language identification (section 6.4).

Two views of Whisper's language ID:
- open-set: argmax over all ~100 Whisper languages (what a naive app gets),
- closed-set: argmax over the five supported languages (what our backend does).
"""

from collections import Counter
from typing import Any

from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.eval_sets import Utterance, iter_utterances
from bhashascribe_eval.predictions import Record, run_cached

OTHER = "other"
SHORT_SECONDS = 3.0


def _predict(ctx: EvalContext, system: str, languages: tuple[str, ...]) -> Any:
    model = ctx.system(system)

    def predict(utt: Utterance) -> Record:
        probs = model.language_probabilities(utt.audio)
        top = max(probs, key=probs.__getitem__)
        closed = max(languages, key=lambda code: probs.get(code, 0.0))
        return {
            "language": utt.language,
            "open": top,
            "open_prob": round(probs[top], 4),
            "closed": closed,
            "probs": {code: round(probs.get(code, 0.0), 4) for code in languages},
            "duration": round(utt.duration, 3),
        }

    return predict


def _accuracy(records: list[Record], key: str) -> float:
    return (
        round(sum(r[key] == r["language"] for r in records) / len(records), 4) if records else 0.0
    )


def summarize(records: list[Record], languages: tuple[str, ...]) -> dict[str, Any]:
    labels = [*languages, OTHER]
    matrix = {gold: Counter[str]() for gold in languages}
    for r in records:
        pred = r["open"] if r["open"] in languages else OTHER
        matrix[r["language"]][pred] += 1
    short = [r for r in records if r["duration"] < SHORT_SECONDS]

    def confusion_rate(gold: str, pred: str) -> float:
        row = matrix[gold]
        total = sum(row.values())
        return round(row[pred] / total, 4) if total else 0.0

    return {
        "n": len(records),
        "accuracy_open": _accuracy(records, "open"),
        "accuracy_closed": _accuracy(records, "closed"),
        "per_language": {
            lang: {
                "n": sum(matrix[lang].values()),
                "accuracy_open": _accuracy([r for r in records if r["language"] == lang], "open"),
                "accuracy_closed": _accuracy(
                    [r for r in records if r["language"] == lang], "closed"
                ),
            }
            for lang in languages
        },
        "confusion": {
            "labels": labels,
            "matrix": [[matrix[g][p] for p in labels] for g in languages],
        },
        "hi_to_mr": confusion_rate("hi", "mr") if "hi" in matrix and "mr" in matrix else None,
        "mr_to_hi": confusion_rate("mr", "hi") if "hi" in matrix and "mr" in matrix else None,
        "short": {
            "max_seconds": SHORT_SECONDS,
            "n": len(short),
            "accuracy_open": _accuracy(short, "open"),
            "accuracy_closed": _accuracy(short, "closed"),
        },
    }


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config
    langs = cfg.languages
    out: dict[str, Any] = {"meta": ctx.meta(), "systems": {}}
    for system in cfg.systems:
        limit = cfg.limit(cfg.lid.max_samples, system)
        per_set: dict[str, Any] = {}
        pooled: list[Record] = []
        predict = _predict(ctx, system, langs)
        for set_name in ctx.available_sets():
            recs: list[Record] = []
            for lang in langs:
                ds = ctx.test_set(set_name, lang, limit)
                recs += run_cached(
                    ctx.predictions_path(system, "lid", f"{set_name}-{lang}"),
                    iter_utterances(ds),
                    predict,
                    total=len(ds),
                    desc=f"{system} lid {set_name}-{lang}",
                )
            per_set[set_name] = summarize(recs, langs)
            pooled += recs
        out["systems"][system] = {"sets": per_set, "all": summarize(pooled, langs)}
    return out

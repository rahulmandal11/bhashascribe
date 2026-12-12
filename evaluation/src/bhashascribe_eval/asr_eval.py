"""ASR accuracy: WER/CER per system x test set x language (section 6.2).

The language is forced to the reference language so WER measures recognition
only; language identification is scored separately in `lid_eval`.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

from bhashascribe_eval.asr_metrics import (
    paired_bootstrap_pvalue,
    score_utterances,
    summarize,
)
from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.eval_sets import TestSetName, Utterance, iter_utterances
from bhashascribe_eval.predictions import Record, run_cached

AudioTransform = Callable[[Utterance], npt.NDArray[np.float32]]

SIGNIFICANCE_LEVEL = 0.05


def transcribe_set(
    ctx: EvalContext,
    system: str,
    set_name: TestSetName,
    language: str,
    *,
    limit: int | None,
    suite: str = "asr",
    condition: str = "",
    transform: AudioTransform | None = None,
) -> list[Record]:
    ds = ctx.test_set(set_name, language, limit)
    model = ctx.system(system)

    def predict(utt: Utterance) -> Record:
        audio = transform(utt) if transform is not None else utt.audio
        out = model.transcribe(audio, language=language)
        return {
            "language": language,
            "ref": utt.text,
            "hyp": out.text,
            "gender": utt.gender,
            "speaker_id": utt.speaker_id,
            "duration": round(utt.duration, 3),
        }

    name = f"{set_name}-{language}" + (f"-{condition}" if condition else "")
    return run_cached(
        ctx.predictions_path(system, suite, name),
        iter_utterances(ds),
        predict,
        total=len(ds),
        desc=f"{system} {suite} {name}",
    )


def score(records: list[Record], language: str) -> dict[str, Any]:
    scored = score_utterances([r["ref"] for r in records], [r["hyp"] for r in records], language)
    return summarize(scored)


def macro(per_language: dict[str, dict[str, Any]], key: str = "wer") -> float:
    values = [v[key] for v in per_language.values()]
    return round(float(np.mean(values)), 4) if values else 0.0


def compare(base: list[Record], new: list[Record], language: str) -> dict[str, Any]:
    """Paired significance of `new` vs `base` on the utterances both systems decoded."""
    new_by_id = {r["id"]: r for r in new}
    pairs = [(b, new_by_id[b["id"]]) for b in base if b["id"] in new_by_id]
    if not pairs:
        return {}
    sb = score_utterances([b["ref"] for b, _ in pairs], [b["hyp"] for b, _ in pairs], language)
    sn = score_utterances([n["ref"] for _, n in pairs], [n["hyp"] for _, n in pairs], language)
    lengths = [s.words.length for s in sb]
    p = paired_bootstrap_pvalue([s.words.errors for s in sb], [s.words.errors for s in sn], lengths)
    return {"n_paired": len(pairs), "p_value": round(p, 4), "significant": p < SIGNIFICANCE_LEVEL}


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config
    sets = ctx.available_sets()
    results: dict[str, Any] = {}
    records: dict[tuple[str, str, str], list[Record]] = {}
    for system in cfg.systems:
        limit = cfg.limit(cfg.asr.max_samples, system)
        by_set: dict[str, Any] = {}
        for set_name in sets:
            per_lang = {}
            for lang in cfg.languages:
                recs = transcribe_set(ctx, system, set_name, lang, limit=limit)
                records[(system, set_name, lang)] = recs
                per_lang[lang] = score(recs, lang)
            by_set[set_name] = {
                "languages": per_lang,
                "macro_wer": macro(per_lang),
                "macro_cer": macro(per_lang, "cer"),
            }
        results[system] = by_set

    comparisons: dict[str, Any] = {}
    if cfg.candidate and cfg.candidate in cfg.systems:
        for set_name in sets:
            comparisons[set_name] = {
                lang: compare(
                    records[(cfg.baseline, set_name, lang)],
                    records[(cfg.candidate, set_name, lang)],
                    lang,
                )
                for lang in cfg.languages
            }

    return {
        "meta": ctx.meta(),
        "test_sets": sets,
        "systems": results,
        "comparisons": {"baseline": cfg.baseline, "candidate": cfg.candidate, **comparisons},
    }

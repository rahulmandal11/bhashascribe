"""Speech -> English translation quality on FLEURS (section 6.5).

FLEURS is n-way parallel: every test utterance's sentence id has an English
reference, which makes this a direct catastrophic-forgetting check.
"""

from typing import Any

import numpy as np
import sacrebleu

from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.eval_sets import TestSetName, Utterance, iter_utterances
from bhashascribe_eval.predictions import Record, run_cached
from bhashascribe_eval.systems import WhisperSystem
from bhashascribe_train.data.fleurs import load_english_references

SET: TestSetName = "fleurs_test"


def corpus_scores(hyps: list[str], refs: list[str]) -> dict[str, Any]:
    if not hyps:
        return {"n": 0, "bleu": 0.0, "chrf": 0.0}
    return {
        "n": len(hyps),
        "bleu": round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2),
        "chrf": round(sacrebleu.corpus_chrf(hyps, [refs]).score, 2),
    }


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config
    english = load_english_references("test")
    out: dict[str, Any] = {
        "meta": ctx.meta(),
        "test_set": SET,
        "metric_notes": "sacrebleu corpus BLEU (13a tokenisation, cased) and chrF2",
        "systems": {},
    }
    for system in cfg.systems:
        limit = cfg.limit(cfg.translation.max_samples, system)
        model = ctx.system(system)
        per_lang: dict[str, Any] = {}
        for lang in cfg.languages:
            ds = ctx.test_set(SET, lang, limit)

            def predict(utt: Utterance, lang: str = lang, model: WhisperSystem = model) -> Record:
                hyp = model.transcribe(utt.audio, language=lang, task="translate").text
                return {"language": lang, "group_id": utt.group_id, "hyp": hyp}

            recs = run_cached(
                ctx.predictions_path(system, "translation", f"{SET}-{lang}"),
                iter_utterances(ds),
                predict,
                total=len(ds),
                desc=f"{system} translate {lang}",
            )
            paired = [(r["hyp"], english[r["group_id"]]) for r in recs if r["group_id"] in english]
            per_lang[lang] = corpus_scores([h for h, _ in paired], [e for _, e in paired])
        out["systems"][system] = {
            "languages": per_lang,
            "macro_bleu": round(float(np.mean([v["bleu"] for v in per_lang.values()])), 2),
            "macro_chrf": round(float(np.mean([v["chrf"] for v in per_lang.values()])), 2),
        }
    return out

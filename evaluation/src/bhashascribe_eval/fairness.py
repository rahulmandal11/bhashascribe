"""WER by speaker gender (section 6.7), computed from the ASR suite's predictions."""

from typing import Any

from bhashascribe_eval.asr_eval import score
from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.predictions import read_records

GENDERS = ("female", "male")


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config
    out: dict[str, Any] = {"meta": ctx.meta(), "systems": {}}
    for system in cfg.systems:
        per_set: dict[str, Any] = {}
        for set_name in ctx.available_sets():
            per_lang: dict[str, Any] = {}
            for lang in cfg.languages:
                recs = read_records(ctx.predictions_path(system, "asr", f"{set_name}-{lang}"))
                groups = {g: [r for r in recs if r["gender"] == g] for g in GENDERS}
                if not all(groups.values()):
                    continue
                stats = {g: score(rs, lang) for g, rs in groups.items()}
                per_lang[lang] = {
                    **stats,
                    "wer_gap_female_minus_male": round(
                        stats["female"]["wer"] - stats["male"]["wer"], 4
                    ),
                    # Overlapping CIs mean the gap is within sampling noise.
                    "ci_overlap": stats["female"]["wer_ci"][0] <= stats["male"]["wer_ci"][1]
                    and stats["male"]["wer_ci"][0] <= stats["female"]["wer_ci"][1],
                }
            per_set[set_name] = per_lang
        out["systems"][system] = per_set
    return out

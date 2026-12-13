"""Error analysis (section 6.8): automatic bucketing plus a markdown report.

Buckets are heuristic and not mutually exclusive; named entities need a human
pass, so the report leaves room for that review.
"""

import random
import re
import unicodedata
from collections import Counter
from typing import Any

import jiwer

from bhashascribe_eval.context import EvalContext
from bhashascribe_eval.predictions import Record, read_records
from bhashascribe_train.data.text import normalize_for_scoring
from bhashascribe_train.languages import get_language

SAMPLES_PER_LANGUAGE = 50
EXAMPLES_PER_BUCKET = 3
SETS = ("fleurs_test", "kathbath_noisy")

_DIGIT = re.compile(r"\d")
_LATIN = re.compile(r"[A-Za-z]")
# Nukta, chandrabindu/anusvara, virama and vowel-length marks across our scripts;
# words that differ only in these are spelling variants rather than misrecognitions.
_VARIANT_MARKS = {
    0x093C,
    0x0901,
    0x0902,
    0x094D,  # Devanagari
    0x09BC,
    0x0981,
    0x0982,
    0x09CD,  # Bengali
    0x0ABC,
    0x0A81,
    0x0A82,
    0x0ACD,  # Gujarati
    0x0B82,
    0x0BCD,  # Tamil
}

BUCKETS = (
    "numbers_dates",
    "code_mixed_english",
    "script_spelling_variant",
    "deletion_heavy",
    "wrong_script_output",
    "other",
)


def _skeleton(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word)
    return "".join(ch for ch in decomposed if ord(ch) not in _VARIANT_MARKS)


def buckets_for(ref: str, hyp: str, language: str) -> list[str]:
    ref_n, hyp_n = normalize_for_scoring(ref, language), normalize_for_scoring(hyp, language)
    found = []
    if _DIGIT.search(ref_n) or _DIGIT.search(hyp_n):
        found.append("numbers_dates")
    if _LATIN.search(ref_n) or _LATIN.search(hyp_n):
        found.append("code_mixed_english")
    if ref_n and hyp_n:
        out = jiwer.process_words(ref_n, hyp_n)
        ref_words, hyp_words = ref_n.split(), hyp_n.split()
        for chunk in out.alignments[0]:
            if chunk.type != "substitute":
                continue
            pairs = zip(
                ref_words[chunk.ref_start_idx : chunk.ref_end_idx],
                hyp_words[chunk.hyp_start_idx : chunk.hyp_end_idx],
                strict=False,
            )
            if any(_skeleton(r) == _skeleton(h) for r, h in pairs):
                found.append("script_spelling_variant")
                break
    if len(hyp_n.split()) < 0.5 * max(len(ref_n.split()), 1):
        found.append("deletion_heavy")
    lang = get_language(language)
    letters = [ch for ch in hyp_n if unicodedata.category(ch)[0] == "L"]
    if letters and sum(lang.is_native_char(ch) for ch in letters) / len(letters) < 0.5:
        found.append("wrong_script_output")
    return found or ["other"]


def _errors(records: list[Record], language: str) -> list[Record]:
    return [
        r
        for r in records
        if normalize_for_scoring(r["ref"], language) != normalize_for_scoring(r["hyp"], language)
    ]


def analyse(ctx: EvalContext, system: str, baseline: str | None = None) -> dict[str, Any]:
    """Bucket a sample of `system`'s errors; examples also carry `baseline`'s output."""
    cfg = ctx.config
    result: dict[str, Any] = {}
    for set_name in SETS:
        if set_name not in ctx.available_sets():
            continue
        per_lang: dict[str, Any] = {}
        for lang in cfg.languages:
            recs = read_records(ctx.predictions_path(system, "asr", f"{set_name}-{lang}"))
            errs = _errors(recs, lang)
            base: dict[str, str] = {}
            if baseline:
                base_path = ctx.predictions_path(baseline, "asr", f"{set_name}-{lang}")
                base = {r["id"]: r["hyp"] for r in read_records(base_path)}
            sample = random.Random(cfg.seed).sample(errs, min(SAMPLES_PER_LANGUAGE, len(errs)))
            counts: Counter[str] = Counter()
            examples: dict[str, list[dict[str, str]]] = {b: [] for b in BUCKETS}
            for r in sample:
                for b in buckets_for(r["ref"], r["hyp"], lang):
                    counts[b] += 1
                    if len(examples[b]) < EXAMPLES_PER_BUCKET:
                        example = {"id": r["id"], "ref": r["ref"], "hyp": r["hyp"]}
                        if r["id"] in base:
                            example["base"] = base[r["id"]]
                        examples[b].append(example)
            per_lang[lang] = {
                "utterances": len(recs),
                "with_errors": len(errs),
                "sampled": len(sample),
                "buckets": {b: counts[b] for b in BUCKETS},
                "examples": {b: ex for b, ex in examples.items() if ex},
            }
        result[set_name] = per_lang
    return result


def render_markdown(analysis: dict[str, Any], system: str, baseline: str | None = None) -> str:
    compared = (
        f" Examples show the reference, `{baseline}` (base) and `{system}`." if baseline else ""
    )
    lines = [
        "# Error analysis",
        "",
        f"System: `{system}`.{compared} Up to {SAMPLES_PER_LANGUAGE} erroneous utterances "
        "sampled per "
        "language and test set (fixed seed), bucketed automatically. Buckets overlap; "
        "named entities are left for manual review.",
        "",
    ]
    for set_name, per_lang in analysis.items():
        lines += [
            f"## {set_name}",
            "",
            "| Language | Errors / total | " + " | ".join(BUCKETS) + " |",
        ]
        lines.append("|---|---|" + "---|" * len(BUCKETS))
        for lang, info in per_lang.items():
            counts = " | ".join(str(info["buckets"][b]) for b in BUCKETS)
            lines.append(f"| {lang} | {info['with_errors']} / {info['utterances']} | {counts} |")
        lines.append("")
        for lang, info in per_lang.items():
            if not info["examples"]:
                continue
            lines += [f"### {set_name} / {lang}", ""]
            for bucket, examples in info["examples"].items():
                lines.append(f"**{bucket}**")
                lines.append("")
                for ex in examples:
                    lines.append(f"- ref: {ex['ref']}")
                    if "base" in ex:
                        lines.append(f"  base: {ex['base']}")
                    lines.append(f"  {'ours' if 'base' in ex else 'hyp'}: {ex['hyp']}")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run(ctx: EvalContext) -> dict[str, Any]:
    cfg = ctx.config
    system = cfg.candidate or cfg.baseline
    baseline = cfg.baseline if cfg.candidate and cfg.baseline in cfg.systems else None
    analysis = analyse(ctx, system, baseline)
    (ctx.results_dir / "error_analysis.md").write_text(
        render_markdown(analysis, system, baseline), encoding="utf-8"
    )
    return {"meta": ctx.meta(), "system": system, "baseline": baseline, "sets": analysis}

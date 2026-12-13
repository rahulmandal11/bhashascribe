"""Merge a trained LoRA adapter into Whisper and export it for inference.

Writes `<output>/merged` (Transformers, fp16 safetensors) and `<output>/ct2`
(CTranslate2 int8, the format the evaluation harness and backend load through
faster-whisper), each with a model card. With `--hub_repo` both are pushed to
the Hugging Face Hub.

    python -m bhashascribe_train.merge_export \
        --adapter ../data/train-runs/whisper-small-lora/best \
        --output ../data/models/bhashascribe-whisper-small
"""

import argparse
import json
import logging
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from bhashascribe_train.languages import get_language

log = logging.getLogger(__name__)

# faster-whisper reads these next to the CTranslate2 weights.
CT2_SIDE_FILES = ("tokenizer.json", "preprocessor_config.json")
TRAINING_SUMMARY = "training_summary.json"


def model_card(
    summary: Mapping[str, Any],
    *,
    base_model: str,
    variant: str,
    results: Mapping[str, Mapping[str, float]] | None = None,
) -> str:
    """Model card text; `results` maps system -> language -> WER on FLEURS test."""
    cfg = summary.get("config", {})
    best = summary.get("best") or {}
    languages = list(cfg.get("data", {}).get("languages", []))
    lora = cfg.get("lora", {})
    optim = cfg.get("optim", {})
    names = ", ".join(f"{get_language(code).name} (`{code}`)" for code in languages)
    lines = [
        "---",
        "license: apache-2.0",
        f"base_model: {base_model}",
        "language: [" + ", ".join(languages) + "]",
        "pipeline_tag: automatic-speech-recognition",
        "tags: [whisper, lora, indic, speech-recognition, speech-translation]",
        "datasets: [google/fleurs, ai4bharat/Kathbath]",
        "---",
        "",
        "# BhashaScribe Whisper-small",
        "",
        f"`{base_model}` fine-tuned with LoRA for speech recognition in {names}, "
        "with speech-to-English translation kept intact. This copy is the "
        f"{variant}.",
        "",
        "## Training",
        "",
        "- Data: FLEURS train (all utterances) and Kathbath train "
        f"({cfg.get('data', {}).get('kathbath', {}).get('max_samples_per_language')} "
        "utterances per language), mixed with temperature sampling "
        f"(alpha = {cfg.get('data', {}).get('language_alpha')}).",
        f"- Translation retention: {cfg.get('data', {}).get('translation_fraction', 0):.0%} of "
        "FLEURS clips are repeated with the English sentence as a `translate` target.",
        f"- LoRA r = {lora.get('r')}, alpha = {lora.get('alpha')}, dropout = "
        f"{lora.get('dropout')} on {', '.join(lora.get('target_modules', []))}.",
        f"- AdamW, learning rate {optim.get('learning_rate')}, "
        f"{optim.get('warmup_steps')} warmup steps, effective batch "
        f"{optim.get('per_device_batch_size', 0) * optim.get('gradient_accumulation_steps', 0)}, "
        f"{summary.get('steps')} steps, fp16.",
        "- On-the-fly augmentation: MUSAN noise at 0-20 dB SNR, telephone band-pass, "
        "low-bitrate codecs, gain and speed changes.",
        "",
    ]
    if best:
        lines += [
            f"## Dev WER (best checkpoint, step {best.get('step')})",
            "",
            "| " + " | ".join(["Language", *languages, "Macro"]) + " |",
            "|" + "---|" * (len(languages) + 2),
            "| WER | "
            + " | ".join(f"{best['wer'][code]:.3f}" for code in languages)
            + f" | {best.get('wer_macro', 0):.3f} |",
            "",
            "Dev sets are 100 held-out utterances per language; see the test results below "
            "for the paired comparison with the base model.",
            "",
        ]
    if results:
        lines += [
            "## FLEURS test WER",
            "",
            "| " + " | ".join(["System", *languages]) + " |",
            "|" + "---|" * (len(languages) + 1),
        ]
        for system, scores in results.items():
            cells = [f"{scores[code]:.3f}" if code in scores else "-" for code in languages]
            lines.append(f"| {system} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += [
        "## Limitations",
        "",
        "- Trained on read speech; conversational, code-mixed and far-field audio remain harder.",
        "- Dev and test numbers come from FLEURS and Kathbath only.",
        "- Text is scored after normalisation (punctuation removed, scripts normalised); "
        "raw output may differ in punctuation and digit style.",
        "",
        "## Licence",
        "",
        "Apache-2.0, as the base model. Training data: FLEURS (CC-BY-4.0) and "
        "Kathbath (CC-BY-4.0).",
        "",
    ]
    return "\n".join(lines)


def merge(adapter: Path, target: Path) -> str:
    """Merge `adapter` into its base model, save it to `target`, return the base model id."""
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    base_model = str(PeftConfig.from_pretrained(str(adapter)).base_model_name_or_path)
    base = WhisperForConditionalGeneration.from_pretrained(
        base_model, torch_dtype=torch.float32, use_kernels=False
    )
    merged = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
    merged.config.forced_decoder_ids = None
    merged.config.use_cache = True
    merged.generation_config.forced_decoder_ids = None
    merged.to(torch.float16).save_pretrained(target)
    processor = WhisperProcessor.from_pretrained(str(adapter))
    processor.save_pretrained(target)
    # Older loaders (and faster-whisper) look for the feature extractor on its own.
    processor.feature_extractor.save_pretrained(target)
    return base_model


def convert_ct2(merged: Path, target: Path, quantization: str) -> None:
    from ctranslate2.converters import TransformersConverter

    converter = TransformersConverter(
        str(merged), copy_files=[name for name in CT2_SIDE_FILES if (merged / name).exists()]
    )
    converter.convert(str(target), quantization=quantization, force=True)


def push(folder: Path, repo_id: str, message: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, exist_ok=True)
    api.upload_folder(folder_path=str(folder), repo_id=repo_id, commit_message=message)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--adapter", type=Path, required=True, help="LoRA adapter directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quantization", default="int8")
    parser.add_argument(
        "--summary", type=Path, help=f"{TRAINING_SUMMARY} (default: next to the adapter)"
    )
    parser.add_argument("--results", type=Path, help="evaluation asr.json for the model card")
    parser.add_argument(
        "--hub_repo", help="push the merged model here and the CT2 one to <repo>-ct2"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    summary_file = args.summary or args.adapter.parent / TRAINING_SUMMARY
    summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {}
    results = fleurs_wer(args.results) if args.results else None

    merged_dir, ct2_dir = args.output / "merged", args.output / "ct2"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    log.info("merging %s", args.adapter)
    base_model = merge(args.adapter, merged_dir)
    log.info("converting to CTranslate2 (%s)", args.quantization)
    convert_ct2(merged_dir, ct2_dir, args.quantization)

    for folder, variant in (
        (merged_dir, "merged Transformers checkpoint (fp16)"),
        (ct2_dir, f"CTranslate2 {args.quantization} export for faster-whisper"),
    ):
        card = model_card(summary, base_model=base_model, variant=variant, results=results)
        (folder / "README.md").write_text(card, encoding="utf-8")
    log.info("wrote %s and %s", merged_dir, ct2_dir)

    if args.hub_repo:
        push(merged_dir, args.hub_repo, "Add merged model")
        push(ct2_dir, f"{args.hub_repo}-ct2", "Add CTranslate2 export")
        log.info("pushed to %s and %s-ct2", args.hub_repo, args.hub_repo)


def fleurs_wer(asr_json: Path) -> dict[str, dict[str, float]]:
    """System -> language -> FLEURS test WER from an evaluation asr.json."""
    data = json.loads(asr_json.read_text(encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for system, sets in data.get("systems", {}).items():
        langs = sets.get("fleurs_test", {}).get("languages", {})
        if langs:
            out[system] = {code: float(v["wer"]) for code, v in langs.items()}
    return out


if __name__ == "__main__":
    main()

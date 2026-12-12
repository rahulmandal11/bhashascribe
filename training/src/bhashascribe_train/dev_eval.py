"""Per-language dev WER during training, and keeping the best adapter by it."""

import json
import logging
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import jiwer
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
    WhisperProcessor,
)
from transformers import logging as hf_logging

from bhashascribe_train.data.schema import SAMPLING_RATE
from bhashascribe_train.data.text import normalize_for_scoring

log = logging.getLogger(__name__)

BEST_DIR = "best"
BEST_FILE = "best.json"


def corpus_wer(refs: list[str], hyps: list[str], language: str) -> float:
    pairs = [
        (normalize_for_scoring(r, language), normalize_for_scoring(h, language))
        for r, h in zip(refs, hyps, strict=True)
    ]
    pairs = [(r, h) for r, h in pairs if r]
    if not pairs:
        return 0.0
    out = jiwer.process_words([r for r, _ in pairs], [h for _, h in pairs])
    errors = out.substitutions + out.deletions + out.insertions
    return errors / max(sum(len(r.split()) for r, _ in pairs), 1)


@dataclass
class DevEvaluator:
    dev: Dataset
    processor: WhisperProcessor
    batch_size: int = 16
    max_new_tokens: int = 225
    _by_language: dict[str, list[int]] = field(init=False)

    def __post_init__(self) -> None:
        groups: dict[str, list[int]] = defaultdict(list)
        for i, (lang, task) in enumerate(zip(self.dev["language"], self.dev["task"], strict=True)):
            if task == "transcribe":
                groups[lang].append(i)
        self._by_language = dict(groups)

    @torch.no_grad()
    def run(self, model: torch.nn.Module) -> tuple[dict[str, float], list[dict[str, str]]]:
        device = next(model.parameters()).device
        autocast = (
            torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext()
        )
        was_training = model.training
        model.eval()
        # Per-batch generation warnings (no attention mask for log-mel input, max_length
        # vs max_new_tokens) are expected here and would flood the training log.
        verbosity = hf_logging.get_verbosity()
        hf_logging.set_verbosity(logging.ERROR)
        metrics: dict[str, float] = {}
        examples: list[dict[str, str]] = []
        try:
            for lang, indices in self._by_language.items():
                refs, hyps = [], []
                for start in range(0, len(indices), self.batch_size):
                    rows = self.dev.select(indices[start : start + self.batch_size])
                    audio = [np.asarray(a, dtype=np.float32) for a in rows["audio"]]
                    features = self.processor.feature_extractor(
                        audio, sampling_rate=SAMPLING_RATE, return_tensors="pt"
                    ).input_features.to(device)
                    with autocast:
                        ids = cast(Any, model).generate(
                            input_features=features,
                            language=lang,
                            task="transcribe",
                            max_new_tokens=self.max_new_tokens,
                            use_cache=True,
                        )
                    hyps += self.processor.tokenizer.batch_decode(
                        ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    )
                    refs += list(rows["text"])
                metrics[lang] = round(corpus_wer(refs, hyps, lang), 4)
                examples += [
                    {"language": lang, "ref": r, "hyp": h}
                    for r, h in zip(refs[:2], hyps[:2], strict=True)
                ]
        finally:
            model.train(was_training)
            hf_logging.set_verbosity(verbosity)
        metrics["macro"] = round(float(np.mean(list(metrics.values()))), 4) if metrics else 0.0
        return metrics, examples


class DevWerCallback(TrainerCallback):
    """Every `every_steps`: dev WER per language, logged; the best adapter is kept in `best/`."""

    def __init__(
        self,
        evaluator: DevEvaluator,
        every_steps: int,
        output_dir: Path,
        *,
        log_examples: int = 4,
        hub_repo: str | None = None,
        best: dict[str, Any] | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.every_steps = every_steps
        self.output_dir = output_dir
        self.log_examples = log_examples
        self.hub_repo = hub_repo
        self.best = best or {}
        self.trainer: Trainer | None = None

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        last = state.global_step >= state.max_steps
        if model is None or (state.global_step % self.every_steps and not last):
            return
        metrics, examples = self.evaluator.run(model)
        log.info("step %d dev WER %s", state.global_step, metrics)
        if self.trainer is not None:
            self.trainer.log({f"dev/wer_{k}": v for k, v in metrics.items()})
        self._log_examples(examples[: self.log_examples], state.global_step)
        if metrics["macro"] < self.best.get("wer_macro", float("inf")):
            self._save_best(model, metrics, state.global_step)

    def _save_best(self, model: torch.nn.Module, metrics: dict[str, float], step: int) -> None:
        self.best = {"step": step, "wer_macro": metrics["macro"], "wer": metrics}
        best_dir = self.output_dir / BEST_DIR
        cast(Any, model).save_pretrained(str(best_dir))
        self.evaluator.processor.save_pretrained(best_dir)
        (self.output_dir / BEST_FILE).write_text(json.dumps(self.best, indent=2), encoding="utf-8")
        log.info("new best dev WER %.4f at step %d", metrics["macro"], step)
        if self.hub_repo:
            from huggingface_hub import HfApi

            api = HfApi()
            api.upload_folder(repo_id=self.hub_repo, folder_path=best_dir, path_in_repo=BEST_DIR)
            api.upload_file(
                repo_id=self.hub_repo,
                path_or_fileobj=self.output_dir / BEST_FILE,
                path_in_repo=BEST_FILE,
            )

    @staticmethod
    def _log_examples(examples: list[dict[str, str]], step: int) -> None:
        try:
            import wandb
        except ImportError:
            return
        if wandb.run is None or not examples:
            return
        table = wandb.Table(columns=["step", "language", "reference", "prediction"])
        for ex in examples:
            table.add_data(step, ex["language"], ex["ref"], ex["hyp"])
        wandb.log({"dev/examples": table})

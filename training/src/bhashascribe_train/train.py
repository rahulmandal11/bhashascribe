"""LoRA fine-tuning of Whisper-small on the mixed Indic training stream.

python -m bhashascribe_train.train --config configs/train_small_lora.yaml
python -m bhashascribe_train.train --config configs/train_small_lora.yaml --smoke
python -m bhashascribe_train.train --config ... --hub_repo user/repo --resume_from_hub
"""

import argparse
import json
import logging
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import (
    Trainer,
    TrainingArguments,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint

from bhashascribe_train.augment import Augmenter
from bhashascribe_train.collator import WhisperCollator
from bhashascribe_train.config import TrainConfig, load_train_config
from bhashascribe_train.data import fleurs
from bhashascribe_train.data.build import (
    SMOKE_DEV_SAMPLES,
    SMOKE_SAMPLES_PER_SOURCE,
    build_dev,
    build_train,
    kathbath_available,
)
from bhashascribe_train.dev_eval import BEST_DIR, BEST_FILE, DevEvaluator, DevWerCallback
from bhashascribe_train.noise_bank import NoiseBank, download_musan_noise

log = logging.getLogger("bhashascribe_train.train")

HUB_CHECKPOINT = "last-checkpoint"
SMOKE_STEPS = 4


def smoke_overrides(cfg: TrainConfig, cap: int) -> TrainConfig:
    return cfg.with_overrides(
        output_dir=Path("outputs/smoke"),
        use_musan=False,
        data={
            "fleurs": {"enabled": True, "max_samples_per_language": cap},
            "kathbath": {**cfg.data.kathbath.model_dump(), "max_samples_per_language": cap},
            "dev_samples_per_language": SMOKE_DEV_SAMPLES // 2,
            "materialize_sources": True,
        },
        optim={
            "max_steps": SMOKE_STEPS,
            "per_device_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "warmup_steps": 0,
            "fp16": False,
        },
        dev={"every_steps": SMOKE_STEPS // 2, "batch_size": 4, "max_new_tokens": 64},
        hub={"repo_id": None},
    )


def fetch_from_hub(repo_id: str, local_dir: Path) -> tuple[Path | None, dict[str, Any]]:
    """Download the last pushed checkpoint and best-so-far record, if any."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        path = Path(
            snapshot_download(
                repo_id,
                allow_patterns=[f"{HUB_CHECKPOINT}/*", BEST_FILE, f"{BEST_DIR}/*"],
                local_dir=local_dir,
            )
        )
    except RepositoryNotFoundError:
        log.info("%s does not exist yet; starting a fresh run", repo_id)
        return None, {}
    checkpoint = path / HUB_CHECKPOINT
    best_file = path / BEST_FILE
    best = json.loads(best_file.read_text(encoding="utf-8")) if best_file.exists() else {}
    return (checkpoint if (checkpoint / "trainer_state.json").exists() else None), best


def local_checkpoint(output_dir: Path) -> tuple[Path | None, dict[str, Any]]:
    """The newest `checkpoint-*` in output_dir and the best-so-far record, if any."""
    last = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None  # type: ignore[no-untyped-call]
    best_file = output_dir / BEST_FILE
    best = json.loads(best_file.read_text(encoding="utf-8")) if best_file.exists() else {}
    return (Path(last) if last else None), best


def checkpoint_step(checkpoint: Path | None) -> int:
    if checkpoint is None:
        return 0
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    return int(state.get("global_step", 0))


def load_model(cfg: TrainConfig) -> PeftModel:
    # transformers swaps layers for prebuilt Hub GPU kernels by default; keep the stock
    # PyTorch modules so training is the same on any GPU and needs no extra download.
    model = WhisperForConditionalGeneration.from_pretrained(cfg.base_model, use_kernels=False)
    # Language and task come from each label's prefix tokens, never from fixed config.
    model.config.forced_decoder_ids = None
    model.config.use_cache = False
    lora = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        target_modules=list(cfg.lora.target_modules),
        bias="none",
    )
    peft_model = get_peft_model(model, lora)
    peft_model.print_trainable_parameters()
    return peft_model


def plan_steps(cfg: TrainConfig, sizes: dict[str, int]) -> int:
    if cfg.optim.max_steps:
        return cfg.optim.max_steps
    examples = sum(sizes.values()) * (1 + cfg.data.translation_fraction)
    return max(1, math.ceil(cfg.optim.epochs * examples / cfg.effective_batch_size))


def report_to(requested: str | None) -> list[str]:
    if requested:
        return [] if requested == "none" else [requested]
    return ["wandb"] if os.environ.get("WANDB_API_KEY") else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/train_small_lora.yaml"))
    parser.add_argument("--smoke", action="store_true", help="a few CPU steps on tiny data")
    parser.add_argument("--max_samples", type=int, help="cap samples per language per source")
    parser.add_argument("--max_steps", type=int)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--hub_repo", help="private HF repo for checkpoints and the best adapter")
    parser.add_argument("--save_steps", type=int, help="checkpoint interval (default from config)")
    parser.add_argument("--resume_from_hub", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="continue from the newest checkpoint in output_dir"
    )
    parser.add_argument("--report_to", choices=["wandb", "none"])
    parser.add_argument("--kathbath_dir", type=Path, help="exported Kathbath subset to read")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "huggingface_hub", "datasets"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    cfg = load_train_config(args.config) if args.config.exists() else TrainConfig()
    if args.smoke or args.max_samples:
        cfg = smoke_overrides(cfg, args.max_samples or SMOKE_SAMPLES_PER_SOURCE)
    overrides: dict[str, Any] = {}
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if args.max_steps:
        overrides["optim"] = {"max_steps": args.max_steps}
    hub_overrides: dict[str, Any] = {}
    if args.hub_repo:
        hub_overrides["repo_id"] = args.hub_repo
    if args.save_steps:
        hub_overrides["save_every_steps"] = args.save_steps
    if hub_overrides:
        overrides["hub"] = hub_overrides
    kathbath_cfg = cfg.data.kathbath.model_dump()
    if args.kathbath_dir:
        kathbath_cfg["local_dir"] = args.kathbath_dir
    if kathbath_cfg["enabled"] and not kathbath_available(kathbath_cfg["local_dir"]):
        log.warning("no Hugging Face token or exported subset; training without Kathbath")
        kathbath_cfg["enabled"] = False
    overrides["data"] = {"kathbath": kathbath_cfg}
    cfg = cfg.with_overrides(**overrides) if overrides else cfg

    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint: Path | None = None
    best: dict[str, Any] = {}
    if args.resume_from_hub:
        if not cfg.hub.repo_id:
            parser.error("--resume_from_hub needs hub.repo_id or --hub_repo")
        checkpoint, best = fetch_from_hub(cfg.hub.repo_id, output_dir / "hub")
        log.info("resuming from %s (best so far: %s)", checkpoint, best.get("wer_macro"))
    elif args.resume:
        checkpoint, best = local_checkpoint(output_dir)
        log.info("resuming from %s (best so far: %s)", checkpoint, best.get("wer_macro"))
    resumed_step = checkpoint_step(checkpoint)

    set_seed(cfg.seed + resumed_step)
    cuda = torch.cuda.is_available()
    processor = WhisperProcessor.from_pretrained(cfg.base_model)
    # A resumed run does not replay skipped batches (that would re-decode hours of
    # audio); it reshuffles with a step-dependent seed instead.
    data_cfg = cfg.data.with_overrides(seed=cfg.data.seed + resumed_step)
    english = fleurs.load_english_references("train") if data_cfg.fleurs.enabled else {}
    train_data, sizes = build_train(data_cfg, processor.tokenizer, english)
    dev = build_dev(data_cfg, processor.tokenizer)
    max_steps = plan_steps(cfg, sizes)
    log.info("training on %s for %d steps (batch %d)", sizes, max_steps, cfg.effective_batch_size)

    noise_bank = None
    if cfg.use_musan:
        try:
            noise_bank = NoiseBank(download_musan_noise(), split="train")
        except Exception as err:  # augmentation degrades gracefully without MUSAN
            log.warning("MUSAN noise unavailable (%s); training without noise mixing", err)
    augmenter = Augmenter(
        cfg.augment, noise_bank, rng=np.random.default_rng(cfg.seed + resumed_step)
    )
    feature_device = "cuda" if cuda else "cpu"
    collator = WhisperCollator(
        processor.feature_extractor,
        decoder_start_token_id=processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>"),
        augment=augmenter,
        feature_device=feature_device,
    )

    model = load_model(cfg)
    callback = DevWerCallback(
        DevEvaluator(dev, processor, cfg.dev.batch_size, cfg.dev.max_new_tokens),
        cfg.dev.every_steps,
        output_dir,
        log_examples=cfg.dev.log_examples,
        hub_repo=cfg.hub.repo_id,
        best=best,
    )
    os.environ.setdefault("WANDB_PROJECT", cfg.wandb_project)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        run_name=output_dir.name,
        seed=cfg.seed,
        max_steps=max_steps,
        per_device_train_batch_size=cfg.optim.per_device_batch_size,
        gradient_accumulation_steps=cfg.optim.gradient_accumulation_steps,
        learning_rate=cfg.optim.learning_rate,
        warmup_steps=cfg.optim.warmup_steps,
        lr_scheduler_type="linear",
        weight_decay=cfg.optim.weight_decay,
        max_grad_norm=cfg.optim.max_grad_norm,
        fp16=cfg.optim.fp16 and cuda,
        activation_checkpointing=cfg.optim.gradient_checkpointing,
        # Non-reentrant checkpointing lets LoRA weights inside checkpointed blocks get
        # gradients even though the encoder input itself does not require grad.
        activation_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=max(1, min(25, max_steps // 10)),
        save_strategy="steps",
        save_steps=cfg.hub.save_every_steps,
        save_total_limit=2,
        eval_strategy="no",
        report_to=report_to(args.report_to),
        remove_unused_columns=False,
        label_names=["labels"],
        # Features are built on the GPU inside the collator, so no worker processes
        # or pinned host memory.
        dataloader_num_workers=0 if feature_device == "cuda" else cfg.optim.dataloader_workers,
        dataloader_pin_memory=False,
        ignore_data_skip=True,
        push_to_hub=cfg.hub.repo_id is not None,
        hub_model_id=cfg.hub.repo_id,
        hub_strategy="checkpoint",
        hub_private_repo=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        data_collator=collator,
        callbacks=[callback],
    )
    callback.trainer = trainer
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

    final_dir = output_dir / "final"
    model.save_pretrained(str(final_dir))
    processor.save_pretrained(final_dir)
    summary = {
        "steps": trainer.state.global_step,
        "best": callback.best,
        "language_sizes": sizes,
        "config": cfg.model_dump(mode="json"),
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if cfg.hub.repo_id:
        trainer.push_to_hub(commit_message="End of training")
    log.info("done: best dev WER %s", callback.best.get("wer_macro"))


if __name__ == "__main__":
    main()

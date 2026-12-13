"""Training helpers; skipped where the optional `train` extra (torch) is not installed."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from transformers import WhisperFeatureExtractor  # noqa: E402

from bhashascribe_train import train  # noqa: E402
from bhashascribe_train.collator import IGNORE_INDEX, WhisperCollator  # noqa: E402
from bhashascribe_train.config import TrainConfig, load_train_config  # noqa: E402
from bhashascribe_train.dev_eval import corpus_wer  # noqa: E402

CONFIG = Path(__file__).parent.parent / "configs" / "train_small_lora.yaml"
SOT = 50258


def _extractor() -> WhisperFeatureExtractor:
    return WhisperFeatureExtractor()  # type: ignore[no-untyped-call]


def _rows() -> list[dict[str, object]]:
    return [
        {"audio": np.zeros(16_000, dtype=np.float32), "labels": [SOT, 1, 2, 3, 50257]},
        {"audio": np.zeros(8_000, dtype=np.float32), "labels": [SOT, 4, 50257]},
    ]


def test_collator_pads_labels_and_drops_start_token() -> None:
    collator = WhisperCollator(_extractor(), decoder_start_token_id=SOT)
    batch = collator(_rows())
    assert batch["input_features"].shape == (2, 80, 3000)
    assert batch["labels"].tolist() == [[1, 2, 3, 50257], [4, 50257, IGNORE_INDEX, IGNORE_INDEX]]


def test_collator_applies_augmentation() -> None:
    seen: list[int] = []

    def augment(audio: np.ndarray) -> np.ndarray:
        seen.append(len(audio))
        return audio + np.float32(0.1)

    collator = WhisperCollator(_extractor(), SOT, augment=augment)
    collator(_rows())
    assert seen == [16_000, 8_000]


def test_shipped_train_config_loads_data_config() -> None:
    cfg = load_train_config(CONFIG)
    assert cfg.effective_batch_size == 32
    assert cfg.lora.r == 32
    assert cfg.data.kathbath.max_samples_per_language == 5000


def test_plan_steps_from_epochs() -> None:
    cfg = TrainConfig().with_overrides(
        optim={"epochs": 2.0, "per_device_batch_size": 8, "gradient_accumulation_steps": 4},
        data={"translation_fraction": 0.0},
    )
    assert train.plan_steps(cfg, {"hi": 160, "bn": 160}) == 20
    fixed = cfg.with_overrides(optim={"max_steps": 7})
    assert train.plan_steps(fixed, {"hi": 160}) == 7


def test_smoke_overrides_keep_runs_tiny() -> None:
    cfg = train.smoke_overrides(load_train_config(CONFIG), cap=8)
    assert cfg.optim.max_steps == train.SMOKE_STEPS
    assert cfg.data.fleurs.max_samples_per_language == 8
    assert cfg.hub.repo_id is None
    assert not cfg.use_musan


def test_checkpoint_step(tmp_path: Path) -> None:
    assert train.checkpoint_step(None) == 0
    (tmp_path / "trainer_state.json").write_text(json.dumps({"global_step": 1500}))
    assert train.checkpoint_step(tmp_path) == 1500


def test_local_checkpoint_picks_newest_and_best(tmp_path: Path) -> None:
    assert train.local_checkpoint(tmp_path / "missing") == (None, {})
    for step in (500, 1000):
        (tmp_path / f"checkpoint-{step}").mkdir()
    (tmp_path / "best.json").write_text(json.dumps({"wer_macro": 0.41}), encoding="utf-8")
    checkpoint, best = train.local_checkpoint(tmp_path)
    assert checkpoint == tmp_path / "checkpoint-1000"
    assert best == {"wer_macro": 0.41}


def test_report_to(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    assert train.report_to(None) == []
    assert train.report_to("none") == []
    monkeypatch.setenv("WANDB_API_KEY", "x")
    assert train.report_to(None) == ["wandb"]


def test_corpus_wer_uses_scoring_normaliser() -> None:
    assert corpus_wer(["नमस्ते, दुनिया।"], ["नमस्ते दुनिया"], "hi") == 0.0
    assert corpus_wer(["a b c d"], ["a b"], "hi") == 0.5

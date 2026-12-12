from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bhashascribe_train.augment import AugmentConfig
from bhashascribe_train.data.filters import FilterConfig
from bhashascribe_train.languages import LANGUAGE_CODES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Strict):
    enabled: bool = True
    max_samples_per_language: int | None = Field(default=None, gt=0)
    # Read an exported copy instead of the Hub (Kathbath on hosts without a token).
    local_dir: Path | None = None


class FiltersConfig(_Strict):
    min_duration: float = Field(default=1.0, ge=0)
    max_duration: float = Field(default=30.0, gt=0)
    max_label_tokens: int = Field(default=448, gt=0)
    min_script_ratio: float = Field(default=0.5, ge=0, le=1)

    def to_filter_config(self) -> FilterConfig:
        return FilterConfig(**self.model_dump())


class DataConfig(_Strict):
    languages: tuple[str, ...] = LANGUAGE_CODES
    seed: int = 42
    streaming: bool = True
    # Pull capped sources into memory before mixing (smoke runs); full runs stream.
    materialize_sources: bool = False
    shuffle_buffer: int = Field(default=1_000, gt=0)
    tokenizer: str = "openai/whisper-small"
    language_alpha: float = Field(default=0.7, ge=0)
    translation_fraction: float = Field(default=0.18, ge=0, le=1)
    filters: FiltersConfig = FiltersConfig()
    fleurs: SourceConfig = SourceConfig()
    kathbath: SourceConfig = SourceConfig(max_samples_per_language=5_000)
    dev_samples_per_language: int = Field(default=100, gt=0)

    @field_validator("languages")
    @classmethod
    def _known_languages(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = sorted(set(value) - set(LANGUAGE_CODES))
        if unknown:
            raise ValueError(f"unsupported languages: {unknown}")
        return value

    def with_overrides(self, **changes: Any) -> "DataConfig":
        return self.model_validate({**self.model_dump(), **changes})


def load_config(path: Path) -> DataConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return DataConfig.model_validate(raw.get("data", raw))


class LoraSettings(_Strict):
    r: int = Field(default=32, gt=0)
    alpha: int = Field(default=64, gt=0)
    dropout: float = Field(default=0.05, ge=0, lt=1)
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


class OptimSettings(_Strict):
    learning_rate: float = Field(default=1e-3, gt=0)
    warmup_steps: int = Field(default=500, ge=0)
    weight_decay: float = Field(default=0.0, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    per_device_batch_size: int = Field(default=8, gt=0)
    gradient_accumulation_steps: int = Field(default=4, gt=0)
    epochs: float = Field(default=2.5, gt=0)
    # Streaming data has no length, so training is bounded by steps; derived from
    # `epochs` and the expected mix size when left unset.
    max_steps: int | None = Field(default=None, gt=0)
    fp16: bool = True
    gradient_checkpointing: bool = True
    dataloader_workers: int = Field(default=0, ge=0)


class DevEvalSettings(_Strict):
    every_steps: int = Field(default=500, gt=0)
    batch_size: int = Field(default=16, gt=0)
    max_new_tokens: int = Field(default=225, gt=0)
    log_examples: int = Field(default=4, ge=0)


class HubSettings(_Strict):
    # Private repo for checkpoints and the best adapter; None disables pushing.
    repo_id: str | None = None
    save_every_steps: int = Field(default=500, gt=0)


class TrainConfig(_Strict):
    base_model: str = "openai/whisper-small"
    seed: int = 42
    output_dir: Path = Path("outputs/whisper-small-lora")
    data: DataConfig = DataConfig()
    lora: LoraSettings = LoraSettings()
    optim: OptimSettings = OptimSettings()
    augment: AugmentConfig = AugmentConfig()
    # MUSAN noise for augmentation (train split of the clips only).
    use_musan: bool = True
    dev: DevEvalSettings = DevEvalSettings()
    hub: HubSettings = HubSettings()
    wandb_project: str = "bhashascribe"

    @property
    def effective_batch_size(self) -> int:
        return self.optim.per_device_batch_size * self.optim.gradient_accumulation_steps

    def with_overrides(self, **changes: Any) -> "TrainConfig":
        merged = self.model_dump()
        for key, value in changes.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}
            else:
                merged[key] = value
        return self.model_validate(merged)


def load_train_config(path: Path) -> TrainConfig:
    loaded: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw: dict[str, Any] = dict(loaded.get("train") or loaded)
    if data_path := raw.pop("data_config", None):
        raw.setdefault("data", load_config(path.parent / data_path).model_dump())
    return TrainConfig.model_validate(raw)

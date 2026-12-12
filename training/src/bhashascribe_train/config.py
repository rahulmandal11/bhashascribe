from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bhashascribe_train.data.filters import FilterConfig
from bhashascribe_train.languages import LANGUAGE_CODES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceConfig(_Strict):
    enabled: bool = True
    max_samples_per_language: int | None = Field(default=None, gt=0)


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

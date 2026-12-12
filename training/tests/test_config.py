from pathlib import Path

import pytest
from pydantic import ValidationError

from bhashascribe_train.config import DataConfig, load_config

CONFIG = Path(__file__).parents[1] / "configs" / "data.yaml"


def test_repo_config_loads() -> None:
    cfg = load_config(CONFIG)
    assert cfg.languages == ("hi", "bn", "mr", "gu", "ta")
    assert cfg.filters.to_filter_config().max_label_tokens == 448


def test_rejects_unknown_language() -> None:
    with pytest.raises(ValidationError, match="unsupported"):
        DataConfig(languages=("hi", "en"))


def test_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        DataConfig.model_validate({"langauges": ["hi"]})


def test_overrides_revalidate() -> None:
    cfg = DataConfig().with_overrides(fleurs={"max_samples_per_language": 8})
    assert cfg.fleurs.max_samples_per_language == 8
    with pytest.raises(ValidationError):
        DataConfig().with_overrides(translation_fraction=2.0)

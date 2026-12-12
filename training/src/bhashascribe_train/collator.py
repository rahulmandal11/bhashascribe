"""Batch assembly for Whisper fine-tuning: augment raw audio, then log-mel features."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from transformers import WhisperFeatureExtractor

from bhashascribe_train.data.schema import SAMPLING_RATE

IGNORE_INDEX = -100

FloatArray = npt.NDArray[np.float32]


@dataclass
class WhisperCollator:
    feature_extractor: WhisperFeatureExtractor
    decoder_start_token_id: int
    augment: Callable[[FloatArray], FloatArray] | None = None
    # Log-mel on the GPU keeps the data path from starving it.
    feature_device: str = "cpu"

    def __call__(self, rows: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        audio = [np.asarray(row["audio"], dtype=np.float32) for row in rows]
        if self.augment is not None:
            audio = [self.augment(a) for a in audio]
        features = self.feature_extractor(
            audio,
            sampling_rate=SAMPLING_RATE,
            return_tensors="pt",
            device=self.feature_device,
        ).input_features

        longest = max(len(row["labels"]) for row in rows)
        labels = torch.full((len(rows), longest), IGNORE_INDEX, dtype=torch.long)
        for i, row in enumerate(rows):
            labels[i, : len(row["labels"])] = torch.as_tensor(row["labels"], dtype=torch.long)
        # The model prepends <|startoftranscript|> itself when shifting labels right.
        if bool((labels[:, 0] == self.decoder_start_token_id).all()):
            labels = labels[:, 1:]
        return {"input_features": features, "labels": labels}

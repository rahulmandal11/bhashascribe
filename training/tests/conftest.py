from collections.abc import Callable
from typing import Any

import pytest

from tests.helpers import wav_bytes

SPECIAL_IDS = {
    "<|startoftranscript|>": 50258,
    "<|endoftext|>": 50257,
    "<|transcribe|>": 50360,
    "<|translate|>": 50359,
    "<|notimestamps|>": 50364,
    "<|hi|>": 50276,
    "<|bn|>": 50302,
    "<|mr|>": 50320,
    "<|gu|>": 50333,
    "<|ta|>": 50287,
}


class FakeTokenizer:
    """One token per character; enough to test label layout and length filtering."""

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [SPECIAL_IDS[t] for t in tokens]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        assert not add_special_tokens
        return [ord(ch) % 50000 for ch in text]


@pytest.fixture
def tokenizer() -> FakeTokenizer:
    return FakeTokenizer()


SAMPLE_TEXT = {
    "hi": "नमस्ते दुनिया",
    "bn": "নমস্কার পৃথিবী",
    "mr": "नमस्कार जग",
    "gu": "નમસ્તે દુનિયા",
    "ta": "வணக்கம் உலகம்",
}


@pytest.fixture
def make_row() -> Callable[..., dict[str, Any]]:
    def _make(
        idx: int,
        language: str = "hi",
        source: str = "fleurs",
        seconds: float = 2.0,
        text: str | None = None,
        speaker: str = "",
        group: str | None = None,
    ) -> dict[str, Any]:
        return {
            "id": f"{source}-{language}-{idx}",
            "group_id": group if group is not None else str(idx),
            "source": source,
            "split": "train",
            "language": language,
            "task": "transcribe",
            "text": text if text is not None else SAMPLE_TEXT[language],
            "speaker_id": speaker,
            "gender": "female",
            "audio_bytes": wav_bytes(seconds),
            "audio_path": None,
        }

    return _make

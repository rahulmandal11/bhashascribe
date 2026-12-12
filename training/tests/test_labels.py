import pytest

from bhashascribe_train.data.labels import encode_labels
from bhashascribe_train.data.schema import Task
from tests.conftest import SPECIAL_IDS, FakeTokenizer


def test_prefix_layout(tokenizer: FakeTokenizer) -> None:
    labels = encode_labels(tokenizer, " नमस्ते ", "hi", "transcribe")
    assert labels[:4] == [
        SPECIAL_IDS["<|startoftranscript|>"],
        SPECIAL_IDS["<|hi|>"],
        SPECIAL_IDS["<|transcribe|>"],
        SPECIAL_IDS["<|notimestamps|>"],
    ]
    assert labels[-1] == SPECIAL_IDS["<|endoftext|>"]
    assert len(labels) == 4 + len("नमस्ते") + 1


def test_translate_task_token(tokenizer: FakeTokenizer) -> None:
    labels = encode_labels(tokenizer, "hello", "ta", "translate")
    assert labels[1:3] == [SPECIAL_IDS["<|ta|>"], SPECIAL_IDS["<|translate|>"]]


@pytest.mark.network
def test_matches_whisper_tokenizer_prefix() -> None:
    from transformers import WhisperTokenizer

    tok = WhisperTokenizer.from_pretrained("openai/whisper-small")
    cases: list[tuple[str, Task]] = [("hi", "transcribe"), ("mr", "translate")]
    for language, task in cases:
        tok.set_prefix_tokens(language=language, task=task, predict_timestamps=False)
        expected = tok("नमस्ते दुनिया").input_ids
        assert encode_labels(tok, "नमस्ते दुनिया", language, task) == expected

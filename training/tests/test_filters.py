import pytest

from bhashascribe_train.data.filters import (
    FilterConfig,
    keep_duration,
    keep_labels,
    keep_text,
    native_script_ratio,
)

CFG = FilterConfig()


@pytest.mark.parametrize(
    ("duration", "kept"), [(0.5, False), (1.0, True), (30.0, True), (30.1, False)]
)
def test_duration_bounds(duration: float, kept: bool) -> None:
    assert keep_duration(duration, CFG) is kept


def test_script_ratio_ignores_digits_and_punctuation() -> None:
    assert native_script_ratio("नमस्ते, 2024!", "hi") == 1.0


def test_script_ratio_counts_latin_against_native() -> None:
    assert 0 < native_script_ratio("मैं office जा रहा हूँ", "hi") < 1


def test_wrong_script_is_rejected() -> None:
    assert not keep_text("வணக்கம்", "hi", "transcribe", CFG)
    assert not keep_text("hello world", "bn", "transcribe", CFG)


def test_code_mixed_transcript_passes() -> None:
    assert keep_text("मैं आज ऑफिस में meeting के बाद घर जाऊँगा", "hi", "transcribe", CFG)


def test_empty_text_is_rejected() -> None:
    assert not keep_text("   ", "hi", "transcribe", CFG)
    assert not keep_text("", "hi", "translate", CFG)


def test_translate_targets_are_english() -> None:
    assert keep_text("Hello world", "hi", "translate", CFG)


def test_label_length_limit() -> None:
    assert keep_labels([1] * 448, CFG)
    assert not keep_labels([1] * 449, CFG)
    assert not keep_labels([], CFG)

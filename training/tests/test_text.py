import pytest

from bhashascribe_train.data.text import DANDA, normalize_for_scoring, normalize_transcript

ZWSP, ZWNJ, ZWJ = chr(0x200B), chr(0x200C), chr(0x200D)
LQUOTE, RQUOTE, APOSTROPHE = chr(0x201C), chr(0x201D), chr(0x2019)
EN_DASH, EM_DASH, ELLIPSIS = chr(0x2013), chr(0x2014), chr(0x2026)
DOUBLE_DANDA = chr(0x0965)


def test_strips_zero_width_characters() -> None:
    assert normalize_transcript(f"नम{ZWJ}स्ते{ZWSP} दुनिया", "hi") == "नमस्ते दुनिया"
    assert ZWNJ not in normalize_transcript(f"কলকাতা{ZWNJ}", "bn")


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        ("hi", "२०२४", "2024"),
        ("bn", "১২৩", "123"),
        ("gu", "૧૨", "12"),
        ("ta", "௧௨", "12"),
        ("mr", "१०", "10"),
    ],
)
def test_native_digits_become_ascii(language: str, text: str, expected: str) -> None:
    assert normalize_transcript(text, language) == expected


def test_unifies_punctuation_and_whitespace() -> None:
    raw = f"{LQUOTE}नमस्ते{RQUOTE} {EN_DASH}  दुनिया {DOUBLE_DANDA}"
    assert normalize_transcript(raw, "hi") == f'"नमस्ते" - दुनिया{DANDA}'


def test_removes_space_before_punctuation() -> None:
    assert normalize_transcript(f"नमस्ते , दुनिया {DANDA}", "hi") == f"नमस्ते, दुनिया{DANDA}"


def test_output_is_stable_under_renormalisation() -> None:
    decomposed = chr(0x0915) + chr(0x093C)  # KA + NUKTA
    out = normalize_transcript(decomposed, "hi")
    assert out == normalize_transcript(out, "hi")


def test_scoring_drops_punctuation_and_case() -> None:
    text = f"नमस्ते, दुनिया{DANDA} Hello!"
    assert normalize_for_scoring(text, "hi") == "नमस्ते दुनिया hello"


def test_scoring_is_idempotent() -> None:
    once = normalize_for_scoring(f"{LQUOTE}வணக்கம்{RQUOTE} {EM_DASH} உலகம்!", "ta")
    assert once == "வணக்கம் உலகம்"
    assert normalize_for_scoring(once, "ta") == once


def test_english_skips_indic_normaliser() -> None:
    assert normalize_transcript(f"  It{APOSTROPHE}s   fine {ELLIPSIS}", "en") == "It's fine..."

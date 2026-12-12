"""Text normalisation shared by training targets and evaluation scoring.

Evaluation imports `normalize_for_scoring` from here so references and hypotheses
always go through exactly the same steps.
"""

import re
import unicodedata
from functools import cache
from typing import Any

from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

DANDA = chr(0x0964)

# ZWSP, ZWNJ, ZWJ, word joiner, BOM, soft hyphen
_ZERO_WIDTH: dict[int, str | None] = dict.fromkeys(
    (0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x00AD), None
)

_SINGLE_QUOTES = (0x2018, 0x2019, 0x201A, 0x201B)
_DOUBLE_QUOTES = (0x201C, 0x201D, 0x201E, 0x00AB, 0x00BB)
_DASHES = (0x2013, 0x2014, 0x2015, 0x2212)
_PUNCT_MAP: dict[int, str] = {
    **dict.fromkeys(_SINGLE_QUOTES, "'"),
    **dict.fromkeys(_DOUBLE_QUOTES, '"'),
    **dict.fromkeys(_DASHES, "-"),
    0x2026: "...",  # ellipsis
    0x0965: DANDA,  # double danda
}

_WHITESPACE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT = re.compile(rf"\s+([,.!?;:{DANDA}])")


@cache
def _indic_normalizer(language: str) -> Any:
    return IndicNormalizerFactory().get_normalizer(language)


def _ascii_digits(text: str) -> str:
    # Sources mix native and ASCII digits for the same numbers; Whisper mostly emits ASCII.
    return "".join(
        str(unicodedata.digit(ch)) if unicodedata.category(ch) == "Nd" else ch for ch in text
    )


def normalize_transcript(text: str, language: str) -> str:
    """Canonical form used for training targets. Keeps punctuation."""
    text = unicodedata.normalize("NFC", text).translate(_ZERO_WIDTH)
    if language != "en":
        text = _indic_normalizer(language).normalize(text)
    text = text.translate(_PUNCT_MAP)
    text = _ascii_digits(text)
    text = _WHITESPACE.sub(" ", text).strip()
    text = _SPACE_BEFORE_PUNCT.sub(r"\1", text)
    return unicodedata.normalize("NFC", text)


def normalize_for_scoring(text: str, language: str) -> str:
    """Form used for WER/CER: transcript normalisation plus punctuation and case folding."""
    text = normalize_transcript(text, language)
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    text = text.replace("'", " ").casefold()
    return _WHITESPACE.sub(" ", text).strip()

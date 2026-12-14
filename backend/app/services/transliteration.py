"""Rule-based romanisation so readers who do not know the script can follow along.

ISO 15919 via indic-transliteration, plus one heuristic: the inherent final vowel
written by the scheme is mostly silent in Hindi, Marathi, Bengali and Gujarati
("नाम" is said "nām", not "nāma"). Tamil marks vowel-less consonants explicitly,
so it is left as is.
"""

import re

from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate

from app.core.languages import LANGUAGES

_SCHEMES = {
    "devanagari": sanscript.DEVANAGARI,
    "bengali": sanscript.BENGALI,
    "gujarati": sanscript.GUJARATI,
    "tamil": sanscript.TAMIL,
}
# Vowels and marks after which a final "a" is pronounced; U+0325 makes r and l
# syllabic (r̥, l̥), so the consonants themselves stay out of the set.
_VOWELS = "aāeēiīoōuū\u0325ṁṃḥ"
# A word of three or more letters ending in consonant + "a".
_FINAL_SCHWA = re.compile(rf"(?<=\w[^\W{_VOWELS}])a\b")


def romanize(text: str, language: str) -> str | None:
    lang = LANGUAGES.get(language)
    if lang is None or not text:
        return None
    roman = transliterate(text, _SCHEMES[lang.script], sanscript.ISO)
    if lang.script != "tamil":
        roman = _FINAL_SCHWA.sub("", roman)
    return str(roman)

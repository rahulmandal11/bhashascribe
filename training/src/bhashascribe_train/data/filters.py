import unicodedata
from dataclasses import dataclass

from bhashascribe_train.languages import get_language


@dataclass(frozen=True, slots=True)
class FilterConfig:
    min_duration: float = 1.0
    max_duration: float = 30.0
    # Whisper's decoder has 448 positions, prefix tokens included.
    max_label_tokens: int = 448
    min_script_ratio: float = 0.5


def native_script_ratio(text: str, language: str) -> float:
    """Share of letters/marks in `text` that belong to the language's script.

    Digits, punctuation and spaces are ignored. Latin letters count against the
    ratio, so occasional code-mixed English words pass while a transcript in
    the wrong script does not.
    """
    lang = get_language(language)
    letters = [ch for ch in text if unicodedata.category(ch)[0] in ("L", "M")]
    if not letters:
        return 0.0
    return sum(lang.is_native_char(ch) for ch in letters) / len(letters)


def keep_duration(duration: float, config: FilterConfig) -> bool:
    return config.min_duration <= duration <= config.max_duration


def keep_text(text: str, language: str, task: str, config: FilterConfig) -> bool:
    if not text.strip():
        return False
    if task == "translate":
        return True
    return native_script_ratio(text, language) >= config.min_script_ratio


def keep_labels(labels: list[int], config: FilterConfig) -> bool:
    return 0 < len(labels) <= config.max_label_tokens

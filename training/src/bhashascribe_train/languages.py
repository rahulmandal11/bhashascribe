from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Language:
    code: str
    name: str
    native_name: str
    script: str
    fleurs_config: str
    # Inclusive Unicode block, used to reject transcripts in the wrong script.
    unicode_range: tuple[int, int]

    def is_native_char(self, char: str) -> bool:
        lo, hi = self.unicode_range
        return lo <= ord(char) <= hi


LANGUAGES: dict[str, Language] = {
    lang.code: lang
    for lang in (
        Language("hi", "Hindi", "हिन्दी", "Devanagari", "hi_in", (0x0900, 0x097F)),
        Language("bn", "Bengali", "বাংলা", "Bengali", "bn_in", (0x0980, 0x09FF)),
        Language("mr", "Marathi", "मराठी", "Devanagari", "mr_in", (0x0900, 0x097F)),
        Language("gu", "Gujarati", "ગુજરાતી", "Gujarati", "gu_in", (0x0A80, 0x0AFF)),
        Language("ta", "Tamil", "தமிழ்", "Tamil", "ta_in", (0x0B80, 0x0BFF)),
    )
}

LANGUAGE_CODES: tuple[str, ...] = tuple(LANGUAGES)


def get_language(code: str) -> Language:
    try:
        return LANGUAGES[code]
    except KeyError:
        supported = ", ".join(LANGUAGE_CODES)
        raise ValueError(f"unsupported language {code!r}; expected one of: {supported}") from None

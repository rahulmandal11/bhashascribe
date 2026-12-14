"""Languages the model is trained for, with the script used to romanise them."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Language:
    code: str
    name: str
    native_name: str
    script: str


LANGUAGES: dict[str, Language] = {
    lang.code: lang
    for lang in (
        Language("hi", "Hindi", "हिन्दी", "devanagari"),
        Language("bn", "Bengali", "বাংলা", "bengali"),
        Language("mr", "Marathi", "मराठी", "devanagari"),
        Language("gu", "Gujarati", "ગુજરાતી", "gujarati"),
        Language("ta", "Tamil", "தமிழ்", "tamil"),
    )
}

import pytest

from bhashascribe_train.languages import LANGUAGE_CODES, LANGUAGES, get_language


def test_supported_languages() -> None:
    assert set(LANGUAGE_CODES) == {"hi", "bn", "mr", "gu", "ta"}


def test_fleurs_configs_follow_naming() -> None:
    for code, lang in LANGUAGES.items():
        assert lang.fleurs_config == f"{code}_in"


@pytest.mark.parametrize(
    ("code", "sample"),
    [("hi", "नमस्ते"), ("bn", "নমস্কার"), ("mr", "नमस्कार"), ("gu", "નમસ્તે"), ("ta", "வணக்கம்")],
)
def test_native_script_detection(code: str, sample: str) -> None:
    lang = get_language(code)
    assert all(lang.is_native_char(c) for c in sample)
    assert not lang.is_native_char("a")


def test_hindi_and_marathi_share_script() -> None:
    assert get_language("hi").unicode_range == get_language("mr").unicode_range


def test_unknown_language_raises() -> None:
    with pytest.raises(ValueError, match="unsupported language 'en'"):
        get_language("en")

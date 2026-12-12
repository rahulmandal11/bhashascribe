import bhashascribe_eval
from bhashascribe_train.languages import LANGUAGE_CODES


def test_package_importable() -> None:
    assert bhashascribe_eval.__version__


def test_shares_language_registry_with_training() -> None:
    assert len(LANGUAGE_CODES) == 5

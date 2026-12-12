from typing import Any

import pytest

from bhashascribe_train.data.leakage import (
    LeakageError,
    assert_no_leakage,
    collect_keys,
    find_leaks,
)


def _row(**overrides: Any) -> dict[str, Any]:
    row = {
        "id": "u1",
        "group_id": "g1",
        "source": "kathbath",
        "language": "hi",
        "task": "transcribe",
        "speaker_id": "s1",
    }
    return {**row, **overrides}


def test_disjoint_splits_pass() -> None:
    train = collect_keys([_row(), _row(id="u2", group_id="g2")])
    test = collect_keys([_row(id="u9", group_id="g9", speaker_id="s9")])
    assert_no_leakage(train, test)


def test_shared_speaker_is_caught() -> None:
    train = collect_keys([_row()])
    test = collect_keys([_row(id="u9", group_id="g9")])
    with pytest.raises(LeakageError, match="speakers"):
        assert_no_leakage(train, test)


def test_shared_utterance_is_caught() -> None:
    leaks = find_leaks(collect_keys([_row()]), collect_keys([_row(speaker_id="s2")]))
    assert set(leaks) == {"utterances", "groups"}


def test_same_speaker_id_in_other_language_is_not_a_leak() -> None:
    train = collect_keys([_row()])
    test = collect_keys([_row(id="u9", group_id="g9", language="ta")])
    assert_no_leakage(train, test)


def test_fleurs_sentence_reused_across_languages_is_caught() -> None:
    train = collect_keys([_row(source="fleurs", id="7-a", group_id="7", speaker_id="")])
    test = collect_keys(
        [_row(source="fleurs", id="7-b", group_id="7", speaker_id="", language="bn")]
    )
    with pytest.raises(LeakageError, match="groups"):
        assert_no_leakage(train, test, name="fleurs/test")


def test_translate_copies_are_ignored() -> None:
    keys = collect_keys([_row(task="translate")])
    assert not keys.utterances and not keys.speakers


def test_empty_speaker_ids_are_ignored() -> None:
    train = collect_keys([_row(speaker_id="")])
    test = collect_keys([_row(id="u2", group_id="g2", speaker_id="")])
    assert_no_leakage(train, test)

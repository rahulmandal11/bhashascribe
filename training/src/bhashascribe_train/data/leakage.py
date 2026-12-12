"""Guard against train/test overlap.

Checked keys:
- utterance: (source, language, id)
- text group: (source, group_id). FLEURS groups are sentence ids shared by every
  language, so a sentence in Hindi train must not appear in Bengali test either.
- speaker: (source, language, speaker_id), when the source publishes speaker ids.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

_LANGUAGE_AGNOSTIC_GROUPS = frozenset({"fleurs"})


class LeakageError(AssertionError):
    pass


@dataclass
class SplitKeys:
    utterances: set[tuple[str, ...]] = field(default_factory=set)
    groups: set[tuple[str, ...]] = field(default_factory=set)
    speakers: set[tuple[str, ...]] = field(default_factory=set)

    def add(self, row: Mapping[str, Any]) -> None:
        source, language = row["source"], row["language"]
        if row.get("task", "transcribe") == "translate":
            # Translate copies reuse the audio of a transcribe row already counted.
            return
        self.utterances.add((source, language, str(row["id"])))
        group_scope = "*" if source in _LANGUAGE_AGNOSTIC_GROUPS else language
        self.groups.add((source, group_scope, str(row["group_id"])))
        if row.get("speaker_id"):
            self.speakers.add((source, language, str(row["speaker_id"])))

    def update(self, rows: Iterable[Mapping[str, Any]]) -> "SplitKeys":
        for row in rows:
            self.add(row)
        return self


def collect_keys(rows: Iterable[Mapping[str, Any]]) -> SplitKeys:
    return SplitKeys().update(rows)


def find_leaks(train: SplitKeys, test: SplitKeys) -> dict[str, set[tuple[str, ...]]]:
    leaks = {
        "utterances": train.utterances & test.utterances,
        "groups": train.groups & test.groups,
        "speakers": train.speakers & test.speakers,
    }
    return {kind: keys for kind, keys in leaks.items() if keys}


def assert_no_leakage(train: SplitKeys, test: SplitKeys, *, name: str = "test") -> None:
    leaks = find_leaks(train, test)
    if leaks:
        details = "; ".join(
            f"{len(keys)} shared {kind} (e.g. {sorted(keys)[:3]})" for kind, keys in leaks.items()
        )
        raise LeakageError(f"train overlaps {name}: {details}")

"""LocalAgreement-2: show text early, but only settle words two decodes agree on.

Each decode of the growing utterance yields a hypothesis. Words at the start of
two consecutive hypotheses are unlikely to change again, so they are committed;
the rest is shown as tentative and may be rewritten by the next decode.
"""

import unicodedata


def _key(word: str) -> str:
    # A word often gains a comma or danda once the next word is heard.
    return "".join(ch for ch in word if not unicodedata.category(ch).startswith("P"))


def agreed_length(a: list[str], b: list[str]) -> int:
    n = 0
    for x, y in zip(a, b, strict=False):
        if _key(x) != _key(y):
            break
        n += 1
    return n


class LocalAgreement:
    def __init__(self) -> None:
        self.committed: list[str] = []
        self._previous: list[str] = []

    def update(self, hypothesis: list[str]) -> list[str]:
        """Record a new hypothesis and return its words after the committed ones."""
        agreed = agreed_length(self._previous, hypothesis)
        # The newest hypothesis may end mid-word, so its last word always waits.
        agreed = min(agreed, len(hypothesis) - 1)
        if agreed > len(self.committed):
            self.committed = hypothesis[:agreed]
        self._previous = hypothesis
        return hypothesis[len(self.committed) :]

    def reset(self) -> None:
        self.committed = []
        self._previous = []

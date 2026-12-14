"""A deterministic stand-in for Whisper in live-mode tests.

Each "word" is a short tone whose pitch names it, so any slice of the audio can
be transcribed consistently: offline, as a growing live buffer, or after a cut.
"""

import numpy as np
import numpy.typing as npt

from app.schemas.transcription import Word
from app.services.inference import DecodedSegment, LiveDecode, WhisperTask

SAMPLE_RATE = 16_000
TONES = {440: "एक", 550: "दो", 660: "तीन", 770: "चार", 880: "पाँच", 990: "छह"}
ENGLISH = {"एक": "one", "दो": "two", "तीन": "three", "चार": "four", "पाँच": "five", "छह": "six"}
WORD_SEC, GAP_SEC, PAUSE_SEC = 0.3, 0.2, 1.2
_BLOCK = SAMPLE_RATE // 10
_ENERGY = 0.02


def speak(utterances: list[list[str]]) -> npt.NDArray[np.float32]:
    """Audio for the given words, with a short gap between words and a pause between utterances."""
    by_word = {word: freq for freq, word in TONES.items()}
    t = np.arange(int(WORD_SEC * SAMPLE_RATE)) / SAMPLE_RATE
    gap = np.zeros(int(GAP_SEC * SAMPLE_RATE), np.float32)
    pause = np.zeros(int(PAUSE_SEC * SAMPLE_RATE), np.float32)
    pieces = [pause]
    for words in utterances:
        for word in words:
            pieces += [(0.3 * np.sin(2 * np.pi * by_word[word] * t)).astype(np.float32), gap]
        pieces.append(pause)
    return np.concatenate(pieces)


def to_pcm(audio: npt.NDArray[np.float32]) -> bytes:
    return (audio * 32767).astype("<i2").tobytes()


def recognise(audio: npt.NDArray[np.float32]) -> list[Word]:
    labels: list[str | None] = []
    for i in range(len(audio) // _BLOCK):
        block = audio[i * _BLOCK : (i + 1) * _BLOCK]
        if float(np.sqrt(np.mean(block**2))) < _ENERGY:
            labels.append(None)
            continue
        freq = np.argmax(np.abs(np.fft.rfft(block))) * SAMPLE_RATE / _BLOCK
        labels.append(TONES[min(TONES, key=lambda f: abs(f - freq))])
    words: list[Word] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            label = labels[start]
            if label is not None:
                words.append(Word(word=label, start=start / 10, end=i / 10, probability=0.9))
            start = i
    return words


class ToyAsr:
    def __init__(self, max_words: int | None = None) -> None:
        self.live_calls: list[tuple[str | None, WhisperTask, int]] = []
        # Like Whisper's token limit: a live decode yields at most this many words.
        self.max_words = max_words

    def detect_language(self, audio: npt.NDArray[np.float32]) -> dict[str, float]:
        return {"mr": 0.9, "hi": 0.1}

    def decode(
        self, audio: npt.NDArray[np.float32], *, language: str, task: WhisperTask, words: bool
    ) -> list[DecodedSegment]:
        found = recognise(audio)
        if not found:
            return []
        text = _text(found, task)
        return [DecodedSegment(found[0].start, found[-1].end, text, found if words else [])]

    def live_decode(
        self,
        audio: npt.NDArray[np.float32],
        *,
        language: str | None,
        task: WhisperTask,
        beam_size: int,
        prefix: str = "",
        words: bool = False,
        retry_full_window: bool = True,
    ) -> LiveDecode:
        self.live_calls.append((language, task, beam_size))
        found = recognise(audio)
        truncated = self.max_words is not None and len(found) > self.max_words
        if truncated:
            found = found[: self.max_words]
        text = _text(found, task) if found else ""
        segments = (
            [DecodedSegment(found[0].start, found[-1].end, text, found if words else [])]
            if found
            else []
        )
        return LiveDecode(language or "mr", 0.97, text, segments, truncated)


def _text(words: list[Word], task: WhisperTask) -> str:
    if task == "translate":
        return " ".join(ENGLISH[w.word] for w in words)
    return " ".join(w.word for w in words)


class EnergyScorer:
    """Voice activity from loudness alone, standing in for Silero."""

    def __call__(self, frames: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        rms = np.sqrt(np.mean(frames**2, axis=1)) if len(frames) else np.zeros(0)
        return np.where(rms > _ENERGY, 0.9, 0.0).astype(np.float32)

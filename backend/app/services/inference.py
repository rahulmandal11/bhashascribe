"""Speech recognition with faster-whisper, behind a small protocol tests can fake."""

import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np
import numpy.typing as npt

from app.core.languages import LANGUAGES
from app.schemas.transcription import (
    Segment,
    Task,
    TranscriptionResponse,
    TranslationSegment,
    Word,
)
from app.services.transliteration import romanize

WhisperTask = Literal["transcribe", "translate"]


@dataclass(frozen=True)
class DecodedSegment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


class Transcriber(Protocol):
    def detect_language(self, audio: npt.NDArray[np.float32]) -> dict[str, float]:
        """Probability per language code over Whisper's whole language set."""
        ...

    def decode(
        self, audio: npt.NDArray[np.float32], *, language: str, task: WhisperTask, words: bool
    ) -> list[DecodedSegment]: ...


# Subtitle-sized segments: split at sentence ends, long pauses, or this length.
MAX_SEGMENT_SEC = 7.0
PAUSE_SEC = 0.8
SENTENCE_ENDS = (".", "?", "!", "।", "॥")
_PREPEND = "\"'“¿([{-"
# faster-whisper's own sets plus the danda; full-width marks written as escapes.
_APPEND = "\"'.\u3002,\uff0c!\uff01?\uff1f:\uff1a”)]}\u3001।॥"
_WINDOW_SEC = 30.0


def split_by_words(
    segment: DecodedSegment, max_sec: float = MAX_SEGMENT_SEC
) -> list[DecodedSegment]:
    """Break a decoded window into readable segments along its word timings."""
    if not segment.words:
        return [segment]
    pieces: list[DecodedSegment] = []
    current: list[Word] = []
    for i, word in enumerate(segment.words):
        current.append(word)
        nxt = segment.words[i + 1] if i + 1 < len(segment.words) else None
        boundary = (
            nxt is None
            or word.word.endswith(SENTENCE_ENDS)
            or nxt.start - word.end >= PAUSE_SEC
            or nxt.end - current[0].start > max_sec
        )
        if boundary:
            text = " ".join(w.word for w in current).strip()
            pieces.append(DecodedSegment(current[0].start, current[-1].end, text, current))
            current = []
    return pieces


class WhisperTranscriber:
    """faster-whisper decoding plus word alignment done in a separate pass.

    The model was fine-tuned on transcripts without timestamp tokens, so asking
    faster-whisper for word timestamps makes it re-decode from the last aligned
    word, where the model tends to loop on the leftover audio. Decoding without
    timestamps (as in evaluation) and then force-aligning the text against one
    encoder pass per segment gives the same words at a fraction of the cost.
    """

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        beam_size: int = 5,
    ) -> None:
        from faster_whisper import WhisperModel

        self.beam_size = beam_size
        self._model = WhisperModel(
            model_id, device=device, compute_type=compute_type, cpu_threads=cpu_threads
        )

    def detect_language(self, audio: npt.NDArray[np.float32]) -> dict[str, float]:
        _, _, probabilities = self._model.detect_language(audio, vad_filter=True)
        return {code: float(p) for code, p in probabilities}

    def decode(
        self, audio: npt.NDArray[np.float32], *, language: str, task: WhisperTask, words: bool
    ) -> list[DecodedSegment]:
        segments, _ = self._model.transcribe(
            audio,
            language=language,
            task=task,
            beam_size=self.beam_size,
            temperature=0.0,
            vad_filter=True,
            without_timestamps=True,
            condition_on_previous_text=False,
        )
        decoded: list[DecodedSegment] = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            piece = DecodedSegment(round(seg.start, 2), round(seg.end, 2), text)
            if words:
                aligned = self._align(audio, piece, list(seg.tokens), language, task)
                decoded.extend(split_by_words(aligned))
            else:
                decoded.append(piece)
        return decoded

    def _align(
        self,
        audio: npt.NDArray[np.float32],
        segment: DecodedSegment,
        tokens: list[int],
        language: str,
        task: WhisperTask,
    ) -> DecodedSegment:
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import merge_punctuations

        rate = self._model.feature_extractor.sampling_rate
        start = max(0.0, segment.start - 0.2)
        end = min(len(audio) / rate, segment.end + 0.2)
        if end - start > _WINDOW_SEC:
            # VAD joined speech across a long silence; the text has no word timings then.
            return segment
        tokenizer = Tokenizer(
            self._model.hf_tokenizer,
            self._model.model.is_multilingual,
            task=task,
            language=language,
        )
        text_tokens = [t for t in tokens if t < tokenizer.eot]
        features = self._model.feature_extractor(audio[int(start * rate) : int(end * rate)])
        num_frames = min(features.shape[-1], self._model.feature_extractor.nb_max_frames)
        encoded = self._model.encode(pad_or_trim(features))
        alignment = self._model.find_alignment(tokenizer, [text_tokens], encoded, num_frames)[0]
        merge_punctuations(alignment, _PREPEND, _APPEND)
        aligned = [
            Word(
                word=w["word"].strip(),
                start=round(start + float(w["start"]), 2),
                end=round(start + float(w["end"]), 2),
                probability=round(float(w["probability"]), 3),
            )
            for w in alignment
            if w["word"].strip()
        ]
        return DecodedSegment(segment.start, segment.end, segment.text, aligned)


def pick_language(probabilities: dict[str, float]) -> tuple[str, float]:
    """Best supported language and its probability renormalised over supported ones.

    Whisper scores ~100 languages; restricting to the five we serve avoids, for
    example, Marathi being labelled as a close relative the model was not tuned on.
    """
    supported = {code: probabilities.get(code, 0.0) for code in LANGUAGES}
    total = sum(supported.values())
    code = max(supported, key=lambda c: supported[c])
    return code, (supported[code] / total if total > 0 else 0.0)


def run_transcription(
    transcriber: Transcriber,
    audio: npt.NDArray[np.float32],
    *,
    duration_sec: float,
    task: Task,
    language: str | None,
    model_version: str,
) -> TranscriptionResponse:
    start = time.perf_counter()
    if language is None:
        language, confidence = pick_language(transcriber.detect_language(audio))
    else:
        confidence = 1.0

    segments: list[Segment] = []
    if task in ("transcribe", "both"):
        segments = [
            Segment(
                start=s.start,
                end=s.end,
                text=s.text,
                text_roman=romanize(s.text, language),
                words=s.words,
            )
            for s in transcriber.decode(audio, language=language, task="transcribe", words=True)
        ]

    translation_segments: list[TranslationSegment] | None = None
    if task in ("translate", "both"):
        translation_segments = [
            TranslationSegment(start=s.start, end=s.end, text=s.text)
            for s in transcriber.decode(audio, language=language, task="translate", words=False)
        ]

    elapsed = time.perf_counter() - start
    return TranscriptionResponse(
        language=language,
        language_confidence=round(confidence, 4),
        duration_sec=duration_sec,
        segments=segments,
        text=" ".join(s.text for s in segments if s.text).strip(),
        translation=(
            " ".join(s.text for s in translation_segments if s.text).strip()
            if translation_segments is not None
            else None
        ),
        translation_segments=translation_segments,
        processing_time_sec=round(elapsed, 3),
        rtf=round(elapsed / duration_sec, 4) if duration_sec > 0 else 0.0,
        model_version=model_version,
    )

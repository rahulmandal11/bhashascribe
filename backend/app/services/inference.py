"""Speech recognition with faster-whisper, behind a small protocol tests can fake."""

import time
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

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
    ) -> "LiveDecode":
        """Decode one live utterance (at most ~12 s), detecting the language if not given.

        If decoding loops, retry with Whisper's full 30 s window, or with
        `retry_full_window=False` cut the repetition off instead.
        """
        ...


@dataclass(frozen=True)
class LiveDecode:
    language: str
    language_confidence: float
    text: str
    segments: list[DecodedSegment]
    # The speech held more text than the decoder could produce; `text` stops at
    # the last complete word and the audio after it still needs decoding.
    truncated: bool = False


# Subtitle-sized segments: split at sentence ends, long pauses, or this length.
MAX_SEGMENT_SEC = 7.0
PAUSE_SEC = 0.8
SENTENCE_ENDS = (".", "?", "!", "।", "॥")
_PREPEND = "\"'“¿([{-"
# faster-whisper's own sets plus the danda; full-width marks written as escapes.
_APPEND = "\"'.\u3002,\uff0c!\uff01?\uff1f:\uff1a”)]}\u3001।॥"
_WINDOW_SEC = 30.0
# Whisper's decoder holds 448 tokens; Gujarati runs to ~31 tokens per second of speech.
_MAX_TOKENS = 448
# Generation budget per second of audio: the most any FLEURS test sentence used,
# plus a third. It bounds how long a decoding loop can run.
_TOKENS_PER_SEC = {"hi": 25, "mr": 25, "ta": 25, "bn": 35, "gu": 65}
_DEFAULT_TOKENS_PER_SEC = 65
# Silence appended after a live utterance before encoding it without 30 s padding.
_LIVE_PAD_SEC = 1.0
# start-of-transcript, language, task and no-timestamps.
_FILE_PROMPT_TOKENS = 4
# Word alignment re-reads the text between the start tokens and end-of-text, so
# longer text cannot be aligned within the decoder's 448 positions.
_MAX_TEXT_TOKENS = _MAX_TOKENS - _FILE_PROMPT_TOKENS - 1
# Windows much shorter than this often decode to nothing at all.
_LIVE_MIN_WINDOW_SEC = 8.0
# faster-whisper's threshold for text that repeats itself (a decoding loop),
# applied to compression_ratio below rather than to UTF-8.
_MAX_COMPRESSION_RATIO = 2.4
# File uploads are decoded in clips of speech spanning at most this much real
# time, pauses included, so a whole clip always fits one window.
_CLIP_SEC = 28.0
# A window that ran out of room is decoded again from its last word, unless that
# leaves less than this on either side (nothing aligned, or nothing left).
_MIN_PROGRESS_SEC = 0.5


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
    """Whisper decoding without timestamps, plus word alignment on the same encoder pass.

    The model was fine-tuned on transcripts without timestamp tokens, so asking
    faster-whisper for word timestamps makes it re-decode from the last aligned
    word, where the model tends to loop on the leftover audio. Decoding without
    timestamps (as in evaluation) and then force-aligning the text against the
    encoder output gives the same words at a fraction of the cost.

    Without timestamps there is no telling where in a window the text stopped,
    so faster-whisper skips whatever did not fit in the decoder's 448 tokens:
    about 14 s of Gujarati. Decoding here works on windows of known audio
    instead, and decodes the audio after the last aligned word again whenever
    a window runs out of room.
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
        """Decode a whole recording, one clip of speech (at most one window) at a time."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        rate = self._model.feature_extractor.sampling_rate
        # Padding adds up to 0.8 s to each span; keep spans well inside a window.
        vad = VadOptions(max_speech_duration_s=_CLIP_SEC - 1)
        spans = [(s["start"] / rate, s["end"] / rate) for s in get_speech_timestamps(audio, vad)]
        queue = deque(group_speech(spans))
        decoded: list[DecodedSegment] = []
        while queue:
            start, end = queue.popleft()
            clip = audio[int(start * rate) : int(end * rate)]
            result, _ = self._decode_window(
                clip,
                language,
                task,
                self.beam_size,
                "",
                words,
                short=False,
                retry_loops=False,
                max_segment_sec=MAX_SEGMENT_SEC,
            )
            decoded += [_shift(seg, start) for seg in result.segments]
            # Word timings show where a window that ran out of room stopped. English
            # translations use a tenth of the tokens and never get there.
            aligned = [w for s in result.segments for w in s.words]
            if result.truncated and aligned and aligned[-1].end >= _MIN_PROGRESS_SEC:
                rest = start + aligned[-1].end
                if end - rest >= _MIN_PROGRESS_SEC:
                    queue.appendleft((rest, end))
        return decoded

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
        """Decode a live utterance with the encoder run once on just its audio.

        Whisper normally pads every input to 30 s, so on a CPU each call costs
        the same ~30 s encoder pass however short the audio. Live utterances are
        a few seconds long; encoding them padded to 8 s instead is 2-4x faster
        and costs about a point of WER on FLEURS. The one encoder
        output is shared by language detection, decoding and word alignment.
        The decoder sometimes loops, typically on a word cut off at the end of
        the audio. Retrying with the full window is slow, so decodes whose tail
        will be decoded again later cut the repetition off instead.
        """
        result, looped = self._decode_window(
            audio,
            language,
            task,
            beam_size,
            prefix,
            words,
            short=True,
            retry_loops=retry_full_window,
            max_segment_sec=_WINDOW_SEC,  # utterances are short; split only at sentence ends
        )
        if looped:
            result, _ = self._decode_window(
                audio,
                result.language,
                task,
                beam_size,
                prefix,
                words,
                short=False,
                retry_loops=False,
                max_segment_sec=_WINDOW_SEC,
            )
        return result

    def _decode_window(
        self,
        audio: npt.NDArray[np.float32],
        language: str | None,
        task: WhisperTask,
        beam_size: int,
        prefix: str,
        words: bool,
        *,
        short: bool,
        retry_loops: bool,
        max_segment_sec: float,
    ) -> tuple[LiveDecode, bool]:
        """Decode at most one window of audio.

        `short` encodes just the audio (padded to 8 s) instead of a full 30 s
        window. A short decode that loops is reported back for a full-window
        retry if `retry_loops`; otherwise the repetition is cut off, and the
        result is marked truncated so the caller decodes the rest again.
        """
        from faster_whisper.audio import pad_or_trim
        from faster_whisper.tokenizer import Tokenizer
        from faster_whisper.transcribe import get_suppressed_tokens

        extractor = self._model.feature_extractor
        rate = extractor.sampling_rate
        seconds = len(audio) / rate
        if short:
            pad_sec = max(_LIVE_PAD_SEC, _LIVE_MIN_WINDOW_SEC - seconds)
            padded = np.concatenate([audio, np.zeros(int(pad_sec * rate), np.float32)])
            features = extractor(padded)[:, : extractor.nb_max_frames]
            # The encoder's strided convolution needs an even number of frames.
            features = features[:, : features.shape[-1] // 2 * 2]
        else:
            # Drop the frame the extractor adds for its 160-sample padding, as
            # faster-whisper's transcribe() does; the published results were
            # measured that way and beam search is sensitive to the difference.
            features = extractor(audio)
            features = pad_or_trim(features[:, : features.shape[-1] - 1])
        num_frames = min(int(seconds * rate) // extractor.hop_length, extractor.nb_max_frames)
        encoded = self._model.encode(features)

        confidence = 1.0
        if language is None:
            scores = self._model.model.detect_language(encoded)[0]
            language, confidence = pick_language({token[2:-2]: p for token, p in scores})

        tokenizer = Tokenizer(
            self._model.hf_tokenizer,
            self._model.model.is_multilingual,
            task=task,
            language=language,
        )
        prompt = [*tokenizer.sot_sequence, tokenizer.no_timestamps]
        prefix_tokens = tokenizer.encode(" " + prefix) if prefix else []
        if len(prompt) + len(prefix_tokens) > _MAX_TOKENS - 32:
            prefix_tokens = []
        prompt += prefix_tokens
        budget = min(
            _MAX_TEXT_TOKENS - len(prefix_tokens),
            int(_TOKENS_PER_SEC.get(language, _DEFAULT_TOKENS_PER_SEC) * seconds) + 16,
        )
        result = self._model.model.generate(
            encoded,
            [prompt],
            beam_size=beam_size,
            max_length=generation_limit(budget, len(prompt)),
            suppress_blank=True,
            suppress_tokens=get_suppressed_tokens(tokenizer, [-1]),
        )[0]
        # The result repeats the forced prefix, so it holds the utterance's full text.
        generated = result.sequences_ids[0]
        truncated = len(generated) - len(prefix_tokens) >= budget
        tokens = [t for t in generated if t < tokenizer.eot]
        text = " ".join(tokenizer.decode(tokens).split())
        kept = text.split()
        if truncated:
            # Out of room mid-sentence, often mid-character in Indic scripts:
            # the last word is cut, so leave it for the caller to decode again.
            kept = kept[:-1]
        if kept and compression_ratio(" ".join(kept)) > _MAX_COMPRESSION_RATIO:
            if short and retry_loops:
                return LiveDecode(language, confidence, text, []), True
            # The word before a loop is where the decoder lost track, and is
            # often half a word; it is decoded again along with the rest.
            kept = trim_repetition(kept)[:-1]
            truncated = True
        # Bytes that do not form a whole character decode to U+FFFD.
        kept = [w for w in kept if "\ufffd" not in w]
        if len(kept) != len(text.split()):
            text = " ".join(kept)
            tokens = tokenizer.encode(" " + text) if text else []

        segment = DecodedSegment(0.0, round(seconds, 2), text)
        segments = [segment] if text else []
        if words and text:
            aligned = self._words(tokenizer, tokens, encoded, num_frames)
            if aligned:
                segment = DecodedSegment(aligned[0].start, aligned[-1].end, text, aligned)
                segments = split_by_words(segment, max_sec=max_segment_sec)
        return LiveDecode(language, confidence, text, segments, truncated), False

    def _words(
        self, tokenizer: Any, tokens: list[int], encoded: Any, num_frames: int
    ) -> list[Word]:
        from faster_whisper.transcribe import merge_punctuations

        if len(tokens) > _MAX_TEXT_TOKENS:
            return []
        alignment = self._model.find_alignment(tokenizer, [tokens], encoded, num_frames)[0]
        merge_punctuations(alignment, _PREPEND, _APPEND)
        return [
            Word(
                word=w["word"].strip(),
                start=round(float(w["start"]), 2),
                end=round(float(w["end"]), 2),
                probability=round(float(w["probability"]), 3),
            )
            for w in alignment
            if w["word"].strip()
        ]


def group_speech(
    spans: list[tuple[float, float]], max_sec: float = _CLIP_SEC
) -> list[tuple[float, float]]:
    """Join speech spans (seconds) into clips at most `max_sec` from start to end."""
    clips: list[tuple[float, float]] = []
    for start, end in spans:
        if clips and end - clips[-1][0] <= max_sec:
            clips[-1] = (clips[-1][0], end)
            continue
        while end - start > max_sec:
            clips.append((start, start + max_sec))
            start += max_sec
        clips.append((start, end))
    return clips


def _shift(segment: DecodedSegment, offset: float) -> DecodedSegment:
    return DecodedSegment(
        round(offset + segment.start, 2),
        round(offset + segment.end, 2),
        segment.text,
        [
            w.model_copy(
                update={"start": round(offset + w.start, 2), "end": round(offset + w.end, 2)}
            )
            for w in segment.words
        ],
    )


def compression_ratio(text: str) -> float:
    """How well `text` compresses, as a sign of a decoding loop.

    Measured with one byte per character: in UTF-8 every Indic character takes
    three bytes sharing a lead byte, so ordinary Tamil or Marathi sentences
    compress past the loop threshold. Within one script the low byte of the
    code point still tells characters apart.
    """
    data = bytes(ord(char) % 256 for char in text)
    return len(data) / len(zlib.compress(data)) if data else 0.0


def generation_limit(new_tokens: int, prompt_tokens: int) -> int:
    """`max_length` that lets CTranslate2's Whisper generate `new_tokens` after a prompt.

    CTranslate2 caps a Whisper decode at min(max_length / 2, max_length - prompt).
    """
    return max(2 * new_tokens, new_tokens + prompt_tokens)


def trim_repetition(words: list[str], *, repeats: int = 3, max_ngram: int = 4) -> list[str]:
    """Words before the first n-gram that repeats back to back `repeats` times."""
    for i in range(len(words)):
        for n in range(1, max_ngram + 1):
            gram = words[i : i + n]
            if len(gram) == n and all(
                words[i + k * n : i + (k + 1) * n] == gram for k in range(1, repeats)
            ):
                return words[:i]
    return words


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

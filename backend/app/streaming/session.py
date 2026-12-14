"""Live transcription state for one client: VAD endpointing plus LocalAgreement-2.

Audio arrives in small chunks. Silero VAD splits it into utterances. While an
utterance is in progress it is re-decoded greedily about once a second and the
words two decodes agree on are committed (`partial`). When the speaker pauses,
the utterance is decoded once more with beam search and word alignment and
emitted as `final` segments, which never change; their translation follows.

With language "auto", the language is locked from the first sentence of at
least two seconds (or from six seconds of continuous speech). A shorter sample
is not enough to tell, say, Marathi from Hindi, so partials wait until then.

Everything here is synchronous and CPU-bound; the WebSocket layer calls it from
a worker thread.
"""

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from app.schemas.streaming import (
    STREAM_SAMPLE_RATE,
    FinalMessage,
    LanguageMessage,
    PartialMessage,
    ServerMessage,
    TranslationMessage,
)
from app.schemas.transcription import Word
from app.services.inference import DecodedSegment, LiveDecode, Transcriber
from app.services.transliteration import romanize
from app.streaming.agreement import LocalAgreement
from app.streaming.vad import FRAME_SAMPLES, FrameScorer

FRAME_SEC = FRAME_SAMPLES / STREAM_SAMPLE_RATE


@dataclass(frozen=True)
class StreamConfig:
    decode_interval_sec: float = 1.0
    # When decoding falls behind, the interval stretches up to this.
    max_decode_interval_sec: float = 4.0
    # No partial once the speaker has paused this long: a final is about to follow.
    partial_pause_sec: float = 0.3
    endpoint_silence_sec: float = 0.7
    # Long enough for a sentence, short enough that the decoder's 448 tokens fit
    # even Gujarati, which tokenises to ~31 tokens per second.
    max_utterance_sec: float = 12.0
    # Speech needed before an utterance may fix the session language.
    language_lock_sec: float = 2.0
    # In auto mode partials start once this much speech can identify the language.
    language_early_lock_sec: float = 6.0
    # Greedy finals in the short window score ~0.6 WER points worse than beam 5
    # on FLEURS but decode ~3x faster, which is what keeps a CPU server live.
    final_beam_size: int = 1
    min_speech_sec: float = 0.25
    pre_roll_sec: float = 0.3
    speech_threshold: float = 0.5
    # Hysteresis: once speaking, a frame only counts as silence below this.
    silence_threshold: float = 0.35
    # Audio kept back from a forced commit, since a word may be cut there.
    force_commit_holdback_sec: float = 1.0


def pcm16_to_float(data: bytes) -> npt.NDArray[np.float32]:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


class StreamSession:
    def __init__(
        self,
        transcriber: Transcriber,
        scorer: FrameScorer,
        *,
        language: str | None,
        translate: bool,
        config: StreamConfig | None = None,
    ) -> None:
        self._asr = transcriber
        self._scorer = scorer
        self._config = config or StreamConfig()
        self.language = language
        self.translate = translate

        self._odd_byte = b""
        self._pending = np.zeros(0, dtype=np.float32)
        self._frame_index = 0
        self._pre_roll: deque[npt.NDArray[np.float32]] = deque(
            maxlen=max(1, round(self._config.pre_roll_sec / FRAME_SEC))
        )
        self._active = False
        self._utterance: list[npt.NDArray[np.float32]] = []
        self._utterance_start = 0
        self._speech_frames = 0
        # Per utterance frame: was it speech? Kept so a forced cut can recount.
        self._is_speech: list[bool] = []
        self._silent_frames = 0
        self._decoded_frames = 0
        self._interval = self._config.decode_interval_sec
        self._agreement = LocalAgreement()
        self._partial_shown = False
        self._next_id = 0
        self._translations: list[tuple[int, str, npt.NDArray[np.float32]]] = []

    @property
    def has_pending_translations(self) -> bool:
        return bool(self._translations)

    def process(self, data: bytes, *, final: bool = False) -> list[ServerMessage]:
        """Consume PCM16 bytes; with `final`, finish the utterance in progress."""
        data = self._odd_byte + data
        self._odd_byte = data[len(data) - len(data) % 2 :]
        audio = np.concatenate([self._pending, pcm16_to_float(data[: len(data) - len(data) % 2])])
        n = len(audio) // FRAME_SAMPLES
        frames = audio[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES)
        self._pending = audio[n * FRAME_SAMPLES :]

        messages: list[ServerMessage] = []
        for frame, probability in zip(frames, self._scorer(frames), strict=True):
            messages += self._step(frame, float(probability))
        if final:
            if self._active:
                self._utterance.append(self._pending)
                messages += self._finalise()
            self._pending = np.zeros(0, dtype=np.float32)
        elif (
            self._active
            and self._decode_due()
            # A final just produced goes out before any new partial work.
            and not any(isinstance(m, FinalMessage) for m in messages)
        ):
            messages += self._partial()
        return messages

    def translate_pending(self) -> list[ServerMessage]:
        """Translate finals emitted so far; kept separate so finals are sent first."""
        messages: list[ServerMessage] = []
        jobs, self._translations = self._translations, []
        for segment_id, language, audio in jobs:
            text = self._asr.live_decode(
                audio, language=language, task="translate", beam_size=self._config.final_beam_size
            ).text
            if text:
                messages.append(TranslationMessage(id=segment_id, text=text))
        return messages

    # Frame-by-frame utterance tracking ------------------------------------------------

    def _step(self, frame: npt.NDArray[np.float32], probability: float) -> list[ServerMessage]:
        cfg = self._config
        self._frame_index += 1
        if not self._active:
            self._pre_roll.append(frame)
            if probability >= cfg.speech_threshold:
                self._active = True
                self._utterance = list(self._pre_roll)
                self._utterance_start = self._frame_index - len(self._utterance)
                self._is_speech = [False] * (len(self._utterance) - 1) + [True]
                self._pre_roll.clear()
                self._speech_frames, self._silent_frames, self._decoded_frames = 1, 0, 0
            return []

        self._utterance.append(frame)
        speech = probability >= cfg.silence_threshold
        self._is_speech.append(speech)
        if speech:
            self._silent_frames = 0
            self._speech_frames += 1
        else:
            self._silent_frames += 1
        if self._silent_frames * FRAME_SEC >= cfg.endpoint_silence_sec:
            return self._finalise()
        if len(self._utterance) * FRAME_SEC >= cfg.max_utterance_sec:
            return self._force_commit()
        return []

    def _decode_due(self) -> bool:
        if self._silent_frames * FRAME_SEC >= self._config.partial_pause_sec:
            return False
        speech_sec = self._speech_frames * FRAME_SEC
        if self.language is None and speech_sec < self._config.language_early_lock_sec:
            return False
        return (len(self._utterance) - self._decoded_frames) * FRAME_SEC >= self._interval

    @property
    def _start_sec(self) -> float:
        return self._utterance_start * FRAME_SEC

    def _audio(self) -> npt.NDArray[np.float32]:
        return np.concatenate(self._utterance) if self._utterance else np.zeros(0, np.float32)

    def _lock_language(self, result: LiveDecode, speech_sec: float) -> list[ServerMessage]:
        if self.language is not None or speech_sec < self._config.language_lock_sec:
            return []
        self.language = result.language
        return [
            LanguageMessage(code=result.language, confidence=round(result.language_confidence, 4))
        ]

    # Decoding ---------------------------------------------------------------------------

    def _partial(self) -> list[ServerMessage]:
        started = time.perf_counter()
        result = self._asr.live_decode(
            self._audio(),
            language=self.language,
            task="transcribe",
            beam_size=1,
            prefix=" ".join(self._agreement.committed),
            retry_full_window=False,
        )
        elapsed = time.perf_counter() - started
        # Back off when a decode takes longer than the audio it waits for, so a
        # busy server keeps up with fewer, larger updates instead of lagging.
        cfg = self._config
        self._interval = min(
            cfg.max_decode_interval_sec, max(cfg.decode_interval_sec, 1.5 * elapsed)
        )
        self._decoded_frames = len(self._utterance)
        messages = self._lock_language(result, self._speech_frames * FRAME_SEC)
        hypothesis = result.text.split()
        if not hypothesis or hypothesis == self._agreement.committed:
            # Nothing new (silence, or a decode that looped): keep what is on screen
            # and leave the agreement state alone for the next decode to build on.
            return messages
        unstable = self._agreement.update(hypothesis)
        self._partial_shown = True
        messages.append(
            PartialMessage(
                id=self._next_id,
                committed=" ".join(self._agreement.committed),
                text=" ".join(unstable),
            )
        )
        return messages

    def _finalise(self) -> list[ServerMessage]:
        audio, start = self._audio(), self._start_sec
        speech_sec = self._speech_frames * FRAME_SEC
        committed = list(self._agreement.committed)
        self._reset_utterance()
        messages: list[ServerMessage] = []
        if speech_sec >= self._config.min_speech_sec:
            messages += self._decode_to_end(audio, start, committed, speech_sec)
        if self._partial_shown and not any(isinstance(m, FinalMessage) for m in messages):
            # Nothing was recognised after all: clear the tentative text on screen.
            messages.append(PartialMessage(id=self._next_id, committed="", text=""))
        self._partial_shown = False
        return messages

    def _decode_to_end(
        self,
        audio: npt.NDArray[np.float32],
        start: float,
        committed: list[str],
        speech_sec: float,
    ) -> list[ServerMessage]:
        """Final segments for a whole utterance, decoding it in parts if need be.

        Fast speech in a token-hungry script can hold more text than Whisper's
        448-token decoder fits even within the utterance cap; the words that fit
        are settled and the audio after them is decoded again.
        """
        messages: list[ServerMessage] = []
        min_samples = int(self._config.min_speech_sec * STREAM_SAMPLE_RATE)
        while True:
            result = self._decode(audio, committed)
            messages += self._lock_language(result, speech_sec)
            messages += self._emit_finals(result.segments, result.language, audio, start)
            words = [w for s in result.segments for w in s.words]
            if not result.truncated or not words:
                return messages
            cut = int(words[-1].end * STREAM_SAMPLE_RATE)
            if cut <= 0 or len(audio) - cut < min_samples:
                return messages
            audio, start, committed = audio[cut:], start + words[-1].end, []

    def _force_commit(self) -> list[ServerMessage]:
        """Finalise a long utterance up to its last complete word and keep the rest."""
        audio, start = self._audio(), self._start_sec
        result = self._decode(audio, self._agreement.committed, forced=True)
        messages = self._lock_language(result, self._speech_frames * FRAME_SEC)
        language, segments = result.language, result.segments
        words = [w for s in segments for w in s.words]
        cut_sec = len(audio) / STREAM_SAMPLE_RATE - self._config.force_commit_holdback_sec
        settled = [w for w in words if w.end <= cut_sec]
        if not settled:
            # No word timings to cut at: settle the whole buffer.
            self._reset_utterance()
            self._partial_shown = False
            return messages + self._emit_finals(segments, language, audio, start)

        # Word timings are approximate, so cut midway to the next word rather than
        # exactly at the end of the last settled one.
        following = words[len(settled)] if len(settled) < len(words) else None
        cut = (settled[-1].end + following.start) / 2 if following else settled[-1].end
        kept = [_keep_words(s, cut) for s in segments]
        messages += self._emit_finals([s for s in kept if s is not None], language, audio, start)
        cut_frames = int(cut / FRAME_SEC)
        self._utterance = self._utterance[cut_frames:]
        self._utterance_start += cut_frames
        self._is_speech = self._is_speech[cut_frames:]
        self._speech_frames = sum(self._is_speech)
        self._decoded_frames = 0
        self._agreement.reset()
        self._partial_shown = False
        return messages

    def _decode(
        self, audio: npt.NDArray[np.float32], committed: list[str], *, forced: bool = False
    ) -> LiveDecode:
        # Committed words were agreed by two decodes already; forcing them as a
        # prefix leaves only the rest of the sentence to generate. Indic scripts
        # take 12-31 tokens per second of speech, so this is most of the cost.
        return self._asr.live_decode(
            audio,
            language=self.language,
            task="transcribe",
            beam_size=self._config.final_beam_size,
            prefix=" ".join(committed),
            words=True,
            # A forced commit keeps only words well before the end of the buffer,
            # and the rest is decoded again, so a loop there can just be cut off.
            retry_full_window=not forced,
        )

    def _emit_finals(
        self,
        segments: list[DecodedSegment],
        language: str,
        audio: npt.NDArray[np.float32],
        offset: float,
    ) -> list[ServerMessage]:
        messages: list[ServerMessage] = []
        for seg in segments:
            if not seg.text:
                continue
            segment_id, self._next_id = self._next_id, self._next_id + 1
            messages.append(
                FinalMessage(
                    id=segment_id,
                    start=round(offset + seg.start, 2),
                    end=round(offset + seg.end, 2),
                    text=seg.text,
                    text_roman=romanize(seg.text, language),
                    words=[
                        w.model_copy(
                            update={
                                "start": round(offset + w.start, 2),
                                "end": round(offset + w.end, 2),
                            }
                        )
                        for w in seg.words
                    ],
                )
            )
            if self.translate:
                lo = max(0, int((seg.start - 0.2) * STREAM_SAMPLE_RATE))
                hi = int((seg.end + 0.2) * STREAM_SAMPLE_RATE)
                self._translations.append((segment_id, language, audio[lo:hi]))
        return messages

    def _reset_utterance(self) -> None:
        self._active = False
        self._utterance = []
        self._speech_frames = self._silent_frames = self._decoded_frames = 0
        self._interval = self._config.decode_interval_sec
        self._agreement.reset()


def _keep_words(segment: DecodedSegment, cut: float) -> DecodedSegment | None:
    words: list[Word] = [w for w in segment.words if w.end <= cut]
    if not words:
        return None
    text = " ".join(w.word for w in words)
    return DecodedSegment(words[0].start, words[-1].end, text, words)

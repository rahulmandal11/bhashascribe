"""Transcript downloads: SubRip subtitles, plain text and JSON."""

from collections.abc import Sequence

from app.schemas.transcription import Segment, TranscriptionResponse, TranslationSegment


def _timestamp(seconds: float) -> str:
    millis = max(0, round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def to_srt(segments: Sequence[Segment | TranslationSegment]) -> str:
    blocks = [
        f"{i}\n{_timestamp(seg.start)} --> {_timestamp(seg.end)}\n{seg.text.strip()}\n"
        for i, seg in enumerate((s for s in segments if s.text.strip()), start=1)
    ]
    return "\n".join(blocks)


def to_txt(result: TranscriptionResponse) -> str:
    parts = [result.text.strip()]
    if result.translation:
        parts += ["", "English translation:", result.translation.strip()]
    return "\n".join(parts) + "\n"


def to_json(result: TranscriptionResponse) -> str:
    return result.model_dump_json(indent=2)

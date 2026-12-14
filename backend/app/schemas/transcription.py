from typing import Literal

from pydantic import BaseModel

Task = Literal["transcribe", "translate", "both"]
OutputFormat = Literal["json", "srt", "txt"]


class Word(BaseModel):
    word: str
    start: float
    end: float
    probability: float


class Segment(BaseModel):
    start: float
    end: float
    text: str
    text_roman: str | None = None
    words: list[Word] = []


class TranslationSegment(BaseModel):
    start: float
    end: float
    text: str


class TranscriptionResponse(BaseModel):
    language: str
    language_confidence: float
    duration_sec: float
    segments: list[Segment]
    text: str
    translation: str | None = None
    translation_segments: list[TranslationSegment] | None = None
    processing_time_sec: float
    rtf: float
    model_version: str

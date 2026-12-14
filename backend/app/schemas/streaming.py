"""Messages exchanged over the live `/stream` WebSocket.

The client sends one `start` message, then binary frames of 16 kHz mono PCM16,
then `stop`. Everything the server sends is one of the models below.
"""

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.transcription import Word

STREAM_SAMPLE_RATE = 16_000


class StartMessage(BaseModel):
    type: Literal["start"]
    language: str = "auto"
    translate: bool = False
    sample_rate: int = STREAM_SAMPLE_RATE


class ReadyMessage(BaseModel):
    type: Literal["ready"] = "ready"
    sample_rate: int = STREAM_SAMPLE_RATE
    max_session_sec: float


class LanguageMessage(BaseModel):
    type: Literal["language"] = "language"
    code: str
    confidence: float


class PartialMessage(BaseModel):
    """The utterance in progress: `committed` is settled, `text` may still change."""

    type: Literal["partial"] = "partial"
    id: int = Field(description="Id the utterance's first final segment will get")
    committed: str
    text: str


class FinalMessage(BaseModel):
    type: Literal["final"] = "final"
    id: int
    start: float
    end: float
    text: str
    text_roman: str | None = None
    words: list[Word] = []


class TranslationMessage(BaseModel):
    type: Literal["translation"] = "translation"
    id: int
    text: str


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str


class PongMessage(BaseModel):
    type: Literal["pong"] = "pong"


class DoneMessage(BaseModel):
    """Sent after `stop` once the remaining audio has been finalised."""

    type: Literal["done"] = "done"


ServerMessage = (
    ReadyMessage
    | LanguageMessage
    | PartialMessage
    | FinalMessage
    | TranslationMessage
    | ErrorMessage
    | PongMessage
    | DoneMessage
)

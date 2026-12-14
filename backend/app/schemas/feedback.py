from typing import Literal

from pydantic import BaseModel, Field

MAX_TEXT_CHARS = 20_000


class FeedbackRequest(BaseModel):
    language: str = Field(min_length=2, max_length=8)
    model_version: str = Field(min_length=1, max_length=100)
    rating: Literal["up", "down"]
    original_text: str = Field(max_length=MAX_TEXT_CHARS)
    corrected_text: str | None = Field(default=None, max_length=MAX_TEXT_CHARS)


class FeedbackResponse(BaseModel):
    status: Literal["received"] = "received"

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.rate_limit import limiter
from app.main import create_app
from app.schemas.transcription import Word
from app.services.inference import DecodedSegment, WhisperTask

FIXTURES = Path(__file__).parent / "fixtures"


class FakeTranscriber:
    """Stands in for faster-whisper: fixed language scores and one segment per task."""

    def __init__(self, language_scores: dict[str, float] | None = None) -> None:
        self.language_scores = language_scores or {"mr": 0.6, "hi": 0.3, "en": 0.1}
        self.calls: list[tuple[str, WhisperTask]] = []

    def detect_language(self, audio: npt.NDArray[np.float32]) -> dict[str, float]:
        return dict(self.language_scores)

    def decode(
        self, audio: npt.NDArray[np.float32], *, language: str, task: WhisperTask, words: bool
    ) -> list[DecodedSegment]:
        self.calls.append((language, task))
        if task == "translate":
            return [DecodedSegment(0.0, 1.5, "My name is Ram.")]
        return [
            DecodedSegment(
                0.0,
                1.5,
                "माझे नाव राम आहे",
                words=[Word(word="माझे", start=0.0, end=0.4, probability=0.91)] if words else [],
            )
        ]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        load_model=False,
        log_json=False,
        benchmarks_dir=tmp_path / "results",
        feedback_dir=tmp_path / "feedback",
        max_duration_sec=5,
        max_audio_mb=1,
        max_video_mb=2,
    )


@pytest.fixture
def app(settings: Settings) -> FastAPI:
    limiter.reset()
    return create_app(settings)


@pytest.fixture
def fake() -> FakeTranscriber:
    return FakeTranscriber()


@pytest.fixture
def client(app: FastAPI, fake: FakeTranscriber) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        app.state.transcriber = fake
        yield test_client

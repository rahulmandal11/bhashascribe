import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import FIXTURES, FakeTranscriber
from tests.media import write_audio, write_video, write_wav

URL = "/api/v1/transcribe"


def post(client: TestClient, path: Path, **data: str):  # type: ignore[no-untyped-def]
    with path.open("rb") as fh:
        return client.post(URL, files={"file": (path.name, fh)}, data=data)


def error_code(response) -> str:  # type: ignore[no-untyped-def]
    return str(response.json()["error"]["code"])


def test_transcribes_with_auto_language(client: TestClient, fake: FakeTranscriber) -> None:
    response = post(client, FIXTURES / "tone_2s.wav")
    assert response.status_code == 200
    body = response.json()
    assert body["language"] == "mr"
    # Renormalised over supported languages: 0.6 / (0.6 + 0.3).
    assert body["language_confidence"] == pytest.approx(0.6667, abs=1e-4)
    assert body["duration_sec"] == pytest.approx(2.0, abs=0.01)
    assert body["text"] == "माझे नाव राम आहे"
    segment = body["segments"][0]
    assert segment["text_roman"] == "mājhē nāv rām āhē"
    assert segment["words"][0] == {"word": "माझे", "start": 0.0, "end": 0.4, "probability": 0.91}
    assert body["translation"] is None
    assert fake.calls == [("mr", "transcribe")]


def test_both_tasks_return_transcript_and_translation(
    client: TestClient, fake: FakeTranscriber
) -> None:
    body = post(client, FIXTURES / "tone_2s.wav", task="both", language="hi").json()
    assert body["language"] == "hi"
    assert body["language_confidence"] == 1.0
    assert body["translation"] == "My name is Ram."
    assert body["translation_segments"] == [{"start": 0.0, "end": 1.5, "text": "My name is Ram."}]
    assert fake.calls == [("hi", "transcribe"), ("hi", "translate")]


def test_translate_only_skips_transcription(client: TestClient) -> None:
    body = post(client, FIXTURES / "tone_2s.wav", task="translate", language="hi").json()
    assert body["segments"] == []
    assert body["translation"] == "My name is Ram."


@pytest.mark.parametrize(
    ("output", "expected"), [("srt", "00:00:00,000 --> 00:00:01,500"), ("txt", "माझे नाव राम आहे\n")]
)
def test_downloads_as_srt_or_text(client: TestClient, output: str, expected: str) -> None:
    response = post(client, FIXTURES / "tone_2s.wav", output=output)
    assert response.status_code == 200
    assert expected in response.text


@pytest.mark.parametrize(
    ("name", "codec"),
    [
        ("note.opus", "libopus"),
        ("clip.ogg", "libopus"),
        ("song.mp3", "libmp3lame"),
        ("rec.webm", "libopus"),
        ("memo.m4a", "aac"),
    ],
)
def test_accepts_common_audio_formats(
    client: TestClient, tmp_path: Path, name: str, codec: str
) -> None:
    path = write_audio(tmp_path / name, codec, 1.5)
    response = post(client, path)
    assert response.status_code == 200, response.text
    assert response.json()["duration_sec"] == pytest.approx(1.5, abs=0.1)


def test_extracts_audio_from_video(client: TestClient, tmp_path: Path) -> None:
    response = post(client, write_video(tmp_path / "talk.mp4", 2.0))
    assert response.status_code == 200, response.text
    assert response.json()["duration_sec"] == pytest.approx(2.0, abs=0.15)


def test_video_without_audio_is_rejected(client: TestClient, tmp_path: Path) -> None:
    response = post(client, write_video(tmp_path / "silent.mp4", 1.0, with_audio=False))
    assert response.status_code == 422
    assert error_code(response) == "no_audio_track"


def test_rejects_unsupported_extension(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "notes.pdf"
    path.write_bytes(b"%PDF-1.4")
    response = post(client, path)
    assert response.status_code == 415
    assert error_code(response) == "unsupported_media_type"


def test_rejects_empty_file(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    response = post(client, path)
    assert response.status_code == 400
    assert error_code(response) == "empty_file"


def test_rejects_undecodable_audio(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "broken.wav"
    path.write_bytes(b"not really audio" * 100)
    response = post(client, path)
    assert response.status_code == 422
    assert error_code(response) == "decode_failed"


def test_rejects_audio_over_the_duration_limit(client: TestClient, tmp_path: Path) -> None:
    response = post(client, write_wav(tmp_path / "long.wav", 8.0))
    assert response.status_code == 413
    assert error_code(response) == "audio_too_long"


def test_rejects_audio_over_the_size_limit(client: TestClient, tmp_path: Path) -> None:
    # 48 kHz 16-bit mono: ~1.4 MB in 4.5 s, over the 1 MB audio limit but under 5 s.
    response = post(client, write_wav(tmp_path / "big.wav", 4.5, rate=160_000))
    assert response.status_code == 413
    assert error_code(response) == "file_too_large"


def test_rejects_uploads_over_the_video_limit(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "huge.mp4"
    path.write_bytes(b"\0" * (3 * 2**20))
    response = post(client, path)
    assert response.status_code == 413
    assert error_code(response) == "file_too_large"


def test_rejects_unknown_language(client: TestClient) -> None:
    response = post(client, FIXTURES / "tone_2s.wav", language="fr")
    assert response.status_code == 422
    assert error_code(response) == "unsupported_language"


def test_rejects_unknown_task(client: TestClient) -> None:
    response = post(client, FIXTURES / "tone_2s.wav", task="summarise")
    assert response.status_code == 422
    assert error_code(response) == "invalid_request"


def test_reports_model_loading(client: TestClient) -> None:
    client.app.state.transcriber = None  # type: ignore[attr-defined]
    response = post(client, FIXTURES / "tone_2s.wav")
    assert response.status_code == 503
    assert error_code(response) == "model_loading"


def test_uploads_are_not_kept_on_disk(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    assert post(client, FIXTURES / "tone_2s.wav").status_code == 200
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"junk" * 100)
    assert post(client, broken).status_code == 422
    assert list(scratch.iterdir()) == []

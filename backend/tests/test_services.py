import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.schemas.transcription import Segment, TranscriptionResponse, TranslationSegment, Word
from app.services import exporters
from app.services.inference import DecodedSegment, pick_language, split_by_words
from app.services.transliteration import romanize


def _result(**overrides: object) -> TranscriptionResponse:
    base: dict[str, object] = {
        "language": "hi",
        "language_confidence": 1.0,
        "duration_sec": 5.0,
        "segments": [
            Segment(start=0.0, end=2.25, text="नमस्ते"),
            Segment(start=3661.5, end=3663.0, text="दुनिया"),
        ],
        "text": "नमस्ते दुनिया",
        "processing_time_sec": 1.0,
        "rtf": 0.2,
        "model_version": "v1",
    }
    return TranscriptionResponse.model_validate({**base, **overrides})


def test_srt_numbers_blocks_and_formats_timestamps() -> None:
    srt = exporters.to_srt(_result().segments)
    assert srt == (
        "1\n00:00:00,000 --> 00:00:02,250\nनमस्ते\n\n2\n01:01:01,500 --> 01:01:03,000\nदुनिया\n"
    )


def test_srt_skips_empty_segments() -> None:
    segments = [
        TranslationSegment(start=0, end=1, text="  "),
        TranslationSegment(start=1, end=2, text="Hi"),
    ]
    assert exporters.to_srt(segments).startswith("1\n00:00:01,000")


def test_text_export_appends_the_translation() -> None:
    text = exporters.to_txt(_result(translation="Hello world"))
    assert text == "नमस्ते दुनिया\n\nEnglish translation:\nHello world\n"


def test_json_export_round_trips() -> None:
    result = _result()
    assert TranscriptionResponse.model_validate(json.loads(exporters.to_json(result))) == result


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        ("मेरा नाम राम है", "hi", "mērā nām rām hai"),
        ("আমার নাম", "bn", "āmār nām"),
        ("મારું નામ", "gu", "māruṁ nām"),
        ("என் பெயர் ராஜு", "ta", "eṉ peyar rāju"),
    ],
)
def test_romanize(text: str, language: str, expected: str) -> None:
    assert romanize(text, language) == expected


def test_romanize_ignores_unknown_languages() -> None:
    assert romanize("hello", "en") is None


def test_pick_language_renormalises_over_supported() -> None:
    code, confidence = pick_language({"ur": 0.5, "hi": 0.3, "mr": 0.1, "en": 0.1})
    assert code == "hi"
    assert confidence == pytest.approx(0.75)


def test_benchmarks_serves_committed_results(client: TestClient, tmp_path: Path) -> None:
    results = tmp_path / "results"
    results.mkdir()
    (results / "asr.json").write_text('{"systems": {}}', encoding="utf-8")
    (results / "notes.json").write_text("{}", encoding="utf-8")
    assert client.get("/api/v1/benchmarks").json() == {"asr": {"systems": {}}}


def test_benchmarks_missing(client: TestClient) -> None:
    response = client.get("/api/v1/benchmarks")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "no_benchmarks"


FEEDBACK = {
    "language": "hi",
    "model_version": "bhashascribe-whisper-small-v1",
    "rating": "down",
    "original_text": "नमस्ते दुनीया",
    "corrected_text": "नमस्ते दुनिया",
}


def test_feedback_is_appended_as_text_only(client: TestClient, tmp_path: Path) -> None:
    response = client.post("/api/v1/feedback", json={**FEEDBACK, "audio": "ignored"})
    assert response.status_code == 201
    files = list((tmp_path / "feedback").glob("*.jsonl"))
    assert len(files) == 1
    record = json.loads(files[0].read_text(encoding="utf-8"))
    assert record["corrected_text"] == "नमस्ते दुनिया"
    assert "audio" not in record
    assert {"id", "received_at"} <= record.keys()


@pytest.mark.parametrize(
    "change", [{"rating": "meh"}, {"original_text": "x" * 20_001}, {"language": ""}]
)
def test_feedback_is_validated(client: TestClient, change: dict[str, str]) -> None:
    response = client.post("/api/v1/feedback", json={**FEEDBACK, **change})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_feedback_is_rate_limited(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BHASHASCRIBE_FEEDBACK_RATE_LIMIT", "2/minute")
    get_settings.cache_clear()
    try:
        codes = [client.post("/api/v1/feedback", json=FEEDBACK).status_code for _ in range(3)]
    finally:
        get_settings.cache_clear()
    assert codes == [201, 201, 429]


def _word(text: str, start: float, end: float) -> Word:
    return Word(word=text, start=start, end=end, probability=0.9)


def test_split_by_words_breaks_at_sentence_ends_and_pauses() -> None:
    words = [
        _word("एक", 0.0, 0.5),
        _word("दो।", 0.5, 1.0),
        _word("तीन", 1.1, 1.6),
        _word("चार", 3.0, 3.5),
    ]
    pieces = split_by_words(DecodedSegment(0.0, 3.5, "एक दो। तीन चार", words))
    assert [(p.start, p.end, p.text) for p in pieces] == [
        (0.0, 1.0, "एक दो।"),
        (1.1, 1.6, "तीन"),
        (3.0, 3.5, "चार"),
    ]


def test_split_by_words_caps_segment_length() -> None:
    words = [_word(f"w{i}", float(i), i + 0.9) for i in range(10)]
    pieces = split_by_words(DecodedSegment(0.0, 9.9, "", words), max_sec=4.0)
    assert [len(p.words) for p in pieces] == [4, 4, 2]
    assert all(p.end - p.start <= 4.0 for p in pieces)


def test_split_by_words_keeps_segments_without_words() -> None:
    segment = DecodedSegment(0.0, 2.0, "text")
    assert split_by_words(segment) == [segment]


def test_trim_repetition_cuts_a_decoding_loop() -> None:
    from app.services.inference import trim_repetition

    looped = ["उसके", "रास्ते", "और", "अणि", "और", "अणि", "और", "अणि", "और"]
    assert trim_repetition(looped) == ["उसके", "रास्ते"]
    assert trim_repetition(["एक", "एक", "एक"]) == []
    clean = ["राम", "ने", "राम", "को", "देखा"]
    assert trim_repetition(clean) == clean


def test_generation_limit_undoes_ctranslate2_halving() -> None:
    from app.services.inference import generation_limit

    for new, prompt in ((444, 4), (100, 4), (50, 300), (0, 10)):
        limit = generation_limit(new, prompt)
        assert min(limit // 2, limit - prompt) == new


def test_group_speech_joins_spans_into_bounded_clips() -> None:
    from app.services.inference import group_speech

    spans = [(0.0, 5.0), (6.0, 12.0), (20.0, 26.0), (27.0, 31.0)]
    assert group_speech(spans, max_sec=15.0) == [(0.0, 12.0), (20.0, 31.0)]
    # A span longer than a clip is split rather than overflowing the window.
    assert group_speech([(1.0, 40.0)], max_sec=15.0) == [(1.0, 16.0), (16.0, 31.0), (31.0, 40.0)]
    assert group_speech([]) == []


def test_compression_ratio_tells_indic_sentences_from_loops() -> None:
    from app.services.inference import _MAX_COMPRESSION_RATIO, compression_ratio

    # A FLEURS Tamil sentence that zlib squeezes past 2.4 when measured in UTF-8.
    sentence = (
        "இந்த பந்தயத்தில் எனக்கு ஒரு பாதை இருக்கிறதா என்பதை இது தீர்மானிக்கும் என்று "
        "கூறினார், ஆனால் பின்பு அவர் பந்தயத்திலேயே இருந்து, தென் கரோலினா முதன்மைப் "
        "போட்டியில் போட்டியிடுவார் என்று தெரிவித்தார்."
    )
    assert compression_ratio(sentence) < _MAX_COMPRESSION_RATIO
    loop = " ".join(["என்று கூறினார்"] * 12)
    assert compression_ratio(loop) > _MAX_COMPRESSION_RATIO
    assert compression_ratio("") == 0.0

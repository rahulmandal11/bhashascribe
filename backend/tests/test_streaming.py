import json
from collections.abc import Iterator
from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.testclient import WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from app.core.config import Settings
from app.main import create_app
from app.schemas.streaming import (
    FinalMessage,
    LanguageMessage,
    PartialMessage,
    ServerMessage,
    TranslationMessage,
)
from app.streaming.agreement import LocalAgreement, agreed_length
from app.streaming.session import StreamConfig, StreamSession
from app.streaming.vad import FRAME_SAMPLES, SileroScorer
from tests.toy_asr import SAMPLE_RATE, EnergyScorer, ToyAsr, recognise, speak, to_pcm

CHUNK_BYTES = SAMPLE_RATE // 4 * 2  # 250 ms of PCM16
FIRST = ["एक", "दो", "तीन", "चार", "पाँच", "छह", "एक", "दो"]
SECOND = ["तीन", "चार", "पाँच", "छह"]


def run_session(session: StreamSession, pcm: bytes) -> list[ServerMessage]:
    messages: list[ServerMessage] = []
    for i in range(0, len(pcm), CHUNK_BYTES):
        messages += session.process(pcm[i : i + CHUNK_BYTES])
        messages += session.translate_pending()
    messages += session.process(b"", final=True)
    messages += session.translate_pending()
    return messages


def committed_never_shrinks(messages: list[ServerMessage]) -> bool:
    shown: dict[int, str] = {}
    for m in messages:
        if isinstance(m, PartialMessage) and m.committed:
            if not m.committed.startswith(shown.get(m.id, "")):
                return False
            shown[m.id] = m.committed
    return True


# LocalAgreement ---------------------------------------------------------------------------


def test_agreed_length_ignores_trailing_punctuation() -> None:
    assert agreed_length(["नमस्ते", "राम"], ["नमस्ते,", "राम", "जी"]) == 2
    assert agreed_length(["a", "b"], ["a", "c"]) == 1


def test_local_agreement_commits_what_two_hypotheses_share() -> None:
    agreement = LocalAgreement()
    assert agreement.update(["one", "two"]) == ["one", "two"]
    assert agreement.committed == []
    assert agreement.update(["one", "two", "three"]) == ["three"]
    assert agreement.committed == ["one", "two"]
    # A later hypothesis that disagrees never takes committed words back.
    agreement.update(["one", "too", "three", "four"])
    assert agreement.committed == ["one", "two"]


# Session ----------------------------------------------------------------------------------


def test_session_streams_partials_then_finals() -> None:
    session = StreamSession(ToyAsr(), EnergyScorer(), language="mr", translate=False)
    messages = run_session(session, to_pcm(speak([FIRST, SECOND])))

    finals = [m for m in messages if isinstance(m, FinalMessage)]
    assert [f.text for f in finals] == [" ".join(FIRST), " ".join(SECOND)]
    assert [f.id for f in finals] == [0, 1]
    assert finals[0].end < finals[1].start
    assert finals[0].words[0].start == pytest.approx(finals[0].start)
    assert finals[0].text_roman
    partials = [m for m in messages if isinstance(m, PartialMessage)]
    assert partials and partials[0].id == 0
    assert any(p.committed for p in partials)
    assert committed_never_shrinks(messages)


def test_session_waits_for_enough_speech_to_lock_language() -> None:
    session = StreamSession(ToyAsr(), EnergyScorer(), language=None, translate=False)
    messages = run_session(session, to_pcm(speak([FIRST, SECOND])))

    kinds = [m.type for m in messages]
    # The first utterance is too short to identify a language early, so no partials
    # appear before it ends; its final then fixes the language for the session.
    assert kinds.index("language") < kinds.index("final")
    assert "partial" not in kinds[: kinds.index("language")]
    assert [m.code for m in messages if isinstance(m, LanguageMessage)] == ["mr"]
    assert session.language == "mr"


def test_session_translates_each_final() -> None:
    session = StreamSession(ToyAsr(), EnergyScorer(), language="mr", translate=True)
    messages = run_session(session, to_pcm(speak([SECOND])))

    final = next(m for m in messages if isinstance(m, FinalMessage))
    translation = next(m for m in messages if isinstance(m, TranslationMessage))
    assert translation.id == final.id
    assert translation.text == "three four five six"
    assert messages.index(final) < messages.index(translation)


def test_long_utterance_is_committed_at_word_boundaries() -> None:
    config = StreamConfig(max_utterance_sec=2.0, force_commit_holdback_sec=0.5)
    session = StreamSession(ToyAsr(), EnergyScorer(), language="mr", translate=False, config=config)
    words = FIRST + SECOND
    messages = run_session(session, to_pcm(speak([words])))

    finals = [m for m in messages if isinstance(m, FinalMessage)]
    assert len(finals) > 1
    assert " ".join(f.text for f in finals) == " ".join(words)
    assert all(a.end <= b.start for a, b in pairwise(finals))


def test_utterance_longer_than_one_decode_is_finalised_in_parts() -> None:
    session = StreamSession(ToyAsr(max_words=3), EnergyScorer(), language="mr", translate=False)
    messages = run_session(session, to_pcm(speak([FIRST])))

    finals = [m for m in messages if isinstance(m, FinalMessage)]
    assert len(finals) == 3
    assert " ".join(f.text for f in finals) == " ".join(FIRST)
    assert all(a.end <= b.start for a, b in pairwise(finals))


def test_silence_alone_produces_nothing() -> None:
    session = StreamSession(ToyAsr(), EnergyScorer(), language="mr", translate=False)
    assert run_session(session, bytes(CHUNK_BYTES * 12)) == []


def test_odd_sized_chunks_are_reassembled() -> None:
    session = StreamSession(ToyAsr(), EnergyScorer(), language="mr", translate=False)
    pcm = to_pcm(speak([SECOND]))
    messages: list[ServerMessage] = []
    for i in range(0, len(pcm), 1001):
        messages += session.process(pcm[i : i + 1001])
    messages += session.process(b"", final=True)
    assert [m.text for m in messages if isinstance(m, FinalMessage)] == [" ".join(SECOND)]


def test_silero_scorer_scores_each_frame() -> None:
    scorer = SileroScorer()
    frames = np.zeros((10, FRAME_SAMPLES), np.float32)
    scores = scorer(frames)
    assert scores.shape == (10,)
    assert float(scores.max()) < 0.5
    assert scorer(np.zeros((0, FRAME_SAMPLES), np.float32)).shape == (0,)


# WebSocket --------------------------------------------------------------------------------


@pytest.fixture
def live_app(settings: Settings) -> FastAPI:
    return make_app(settings)


def make_app(settings: Settings, **overrides: Any) -> FastAPI:
    app = create_app(settings.model_copy(update=overrides))
    app.state.frame_scorer = EnergyScorer
    return app


@pytest.fixture
def live_client(live_app: FastAPI) -> Iterator[TestClient]:
    with TestClient(live_app) as client:
        live_app.state.transcriber = ToyAsr()
        yield client


def start(ws: WebSocketTestSession, **fields: Any) -> dict[str, Any]:
    ws.send_text(json.dumps({"type": "start", **fields}))
    reply: dict[str, Any] = ws.receive_json()
    return reply


def stream_all(ws: WebSocketTestSession, pcm: bytes) -> list[dict[str, Any]]:
    for i in range(0, len(pcm), CHUNK_BYTES):
        ws.send_bytes(pcm[i : i + CHUNK_BYTES])
    ws.send_text(json.dumps({"type": "stop"}))
    messages: list[dict[str, Any]] = []
    while True:
        message = ws.receive_json()
        messages.append(message)
        if message["type"] in ("done", "error"):
            return messages


def test_stream_end_to_end_matches_offline_transcript(live_client: TestClient) -> None:
    audio = speak([FIRST, SECOND])
    with live_client.websocket_connect("/api/v1/stream") as ws:
        ready = start(ws, language="auto", translate=True)
        messages = stream_all(ws, to_pcm(audio))

    assert ready == {"type": "ready", "sample_rate": 16000, "max_session_sec": 300.0}
    kinds = [m["type"] for m in messages]
    assert kinds[-1] == "done"
    assert kinds.index("language") < kinds.index("final")

    finals = [m for m in messages if m["type"] == "final"]
    ids = [f["id"] for f in finals]
    assert ids == sorted(set(ids)), "each final is sent once, in order"
    for m in messages:
        if m["type"] == "translation":
            assert m["id"] in ids[: ids.index(m["id"]) + 1]
            assert kinds.index("final") < messages.index(m)

    offline = " ".join(w.word for w in recognise(audio))
    assert " ".join(f["text"] for f in finals) == offline


def test_stream_answers_ping(live_client: TestClient) -> None:
    with live_client.websocket_connect("/api/v1/stream") as ws:
        start(ws, language="hi")
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json() == {"type": "pong"}
        ws.send_text(json.dumps({"type": "stop"}))
        assert ws.receive_json() == {"type": "done"}


@pytest.mark.parametrize(
    ("first", "code"),
    [
        ({"type": "start", "language": "fr"}, "unsupported_language"),
        ({"type": "start", "sample_rate": 44100}, "unsupported_sample_rate"),
        ({"type": "hello"}, "invalid_start"),
    ],
)
def test_stream_rejects_bad_start(
    live_client: TestClient, first: dict[str, Any], code: str
) -> None:
    with live_client.websocket_connect("/api/v1/stream") as ws:
        ws.send_text(json.dumps(first))
        assert ws.receive_json()["code"] == code
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_stream_rejects_audio_before_start(live_client: TestClient) -> None:
    with live_client.websocket_connect("/api/v1/stream") as ws:
        ws.send_bytes(bytes(100))
        assert ws.receive_json()["code"] == "invalid_start"


def test_stream_rejects_oversized_frames(live_client: TestClient) -> None:
    with live_client.websocket_connect("/api/v1/stream") as ws:
        start(ws, language="mr")
        ws.send_bytes(bytes(SAMPLE_RATE * 2 * 5))
        assert ws.receive_json()["code"] == "frame_too_large"


def test_stream_rejects_unknown_messages(live_client: TestClient) -> None:
    with live_client.websocket_connect("/api/v1/stream") as ws:
        start(ws, language="mr")
        ws.send_text("not json")
        assert ws.receive_json()["code"] == "invalid_message"


def test_stream_closes_idle_sessions(settings: Settings) -> None:
    app = make_app(settings, live_idle_timeout_sec=0.2)
    with TestClient(app) as client:
        app.state.transcriber = ToyAsr()
        with client.websocket_connect("/api/v1/stream") as ws:
            start(ws, language="mr")
            assert ws.receive_json()["code"] == "idle_timeout"


def test_stream_ends_sessions_at_the_length_limit(settings: Settings) -> None:
    app = make_app(settings, live_max_session_sec=2.0)
    with TestClient(app) as client:
        app.state.transcriber = ToyAsr()
        with client.websocket_connect("/api/v1/stream") as ws:
            start(ws, language="mr")
            pcm = to_pcm(speak([SECOND, SECOND]))
            for i in range(0, len(pcm), CHUNK_BYTES):
                ws.send_bytes(pcm[i : i + CHUNK_BYTES])
                if i >= SAMPLE_RATE * 2 * 2:
                    break
            messages: list[dict[str, Any]] = []
            while not messages or messages[-1]["type"] != "done":
                messages.append(ws.receive_json())
    assert any(m.get("code") == "session_limit" for m in messages)


def test_stream_turns_away_extra_sessions(settings: Settings) -> None:
    app = make_app(settings, max_live_sessions=1)
    with TestClient(app) as client:
        app.state.transcriber = ToyAsr()
        with client.websocket_connect("/api/v1/stream") as first:
            start(first, language="mr")
            assert client.get("/api/v1/health").json()["live_sessions"] == 1
            with client.websocket_connect("/api/v1/stream") as second:
                assert second.receive_json()["code"] == "busy"
        assert client.get("/api/v1/health").json()["live_sessions"] == 0


def test_stream_reports_model_loading(live_app: FastAPI) -> None:
    with TestClient(live_app) as client, client.websocket_connect("/api/v1/stream") as ws:
        assert ws.receive_json()["code"] == "model_loading"


def test_stream_refuses_other_origins(live_client: TestClient) -> None:
    with (
        pytest.raises(WebSocketDisconnect),
        live_client.websocket_connect(
            "/api/v1/stream", headers={"origin": "https://elsewhere.example"}
        ) as ws,
    ):
        ws.receive_json()
    with live_client.websocket_connect(
        "/api/v1/stream", headers={"origin": "http://localhost:3000"}
    ) as ws:
        assert start(ws, language="mr")["type"] == "ready"

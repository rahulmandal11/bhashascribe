import pytest

from bhashascribe_eval.streaming_eval import Event, clip_metrics, http_base, rewrite_rate


def test_rewrite_rate_counts_changes_but_not_appended_text() -> None:
    assert rewrite_rate("नमस्ते राम", "नमस्ते राम जी") == 0.0
    assert rewrite_rate("abcd", "abXd efg") == pytest.approx(0.25)
    assert rewrite_rate("", "anything") == 0.0


def test_clip_metrics_reads_latency_and_text_from_events() -> None:
    events = [
        Event(0.1, {"type": "ready"}),
        Event(2.0, {"type": "partial", "id": 0, "committed": "", "text": "नम"}),
        Event(3.0, {"type": "partial", "id": 0, "committed": "नमस्ते", "text": "राम"}),
        Event(4.5, {"type": "final", "id": 0, "start": 0.5, "end": 3.2, "text": "नमस्ते राम"}),
        Event(6.0, {"type": "final", "id": 1, "start": 3.5, "end": 5.0, "text": "जी"}),
        Event(6.1, {"type": "done"}),
    ]
    metrics = clip_metrics(events, onset=0.5, speech_end=5.2)
    assert metrics["hyp_stream"] == "नमस्ते राम जी"
    assert metrics["first_word_latency"] == pytest.approx(1.5)
    assert metrics["finalisation_latency"] == pytest.approx(0.8)
    assert metrics["partials"] == 2
    assert metrics["rewrites"] == [0.0]


def test_http_base_follows_websocket_scheme() -> None:
    assert http_base("ws://127.0.0.1:7860/api/v1/stream") == "http://127.0.0.1:7860"
    assert http_base("wss://api.example.com/api/v1/stream") == "https://api.example.com"

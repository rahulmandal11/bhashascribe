from fastapi.testclient import TestClient

from app import __version__


def test_health_reports_model_status(client: TestClient) -> None:
    body = client.get("/api/v1/health").json()
    assert body == {
        "status": "ok",
        "version": __version__,
        "model_loaded": True,
        "model_version": "bhashascribe-whisper-small-v1",
        "live_sessions": 0,
        "live_sessions_limit": 2,
    }


def test_health_before_the_model_loads(client: TestClient) -> None:
    client.app.state.transcriber = None  # type: ignore[attr-defined]
    assert client.get("/api/v1/health").json()["model_loaded"] is False


def test_cors_allows_configured_origin(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"Origin": "http://localhost:3000"})
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"


def test_cors_rejects_other_origins(client: TestClient) -> None:
    response = client.get("/api/v1/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_every_response_carries_a_request_id(client: TestClient) -> None:
    assert len(client.get("/api/v1/health").headers["X-Request-ID"]) == 32
    echoed = client.get("/api/v1/health", headers={"X-Request-ID": "abc"})
    assert echoed.headers["X-Request-ID"] == "abc"


def test_languages_lists_the_five_supported(client: TestClient) -> None:
    body = client.get("/api/v1/languages").json()
    assert [lang["code"] for lang in body["languages"]] == ["hi", "bn", "mr", "gu", "ta"]
    assert body["auto_detect"] is True

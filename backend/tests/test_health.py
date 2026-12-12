from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app


def test_health_reports_status_and_version() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__, "model_loaded": False}


def test_cors_allows_configured_origin() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/api/v1/health", headers={"Origin": "http://localhost:3000"})

    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"

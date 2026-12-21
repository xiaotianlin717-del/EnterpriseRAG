from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_security_headers():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"


def test_api_responses_are_not_cacheable():
    with TestClient(app) as client:
        response = client.get("/api/v1/conversations/")

    assert response.status_code == 200
    assert response.headers["Cache-Control"] == "no-store"
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]


def test_cors_defaults_to_same_origin():
    with TestClient(app) as client:
        response = client.get(
            "/health",
            headers={"Origin": "https://evil.example"},
        )

    assert "access-control-allow-origin" not in response.headers

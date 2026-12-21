import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.app.core.http_security import (
    parse_cors_origins,
    validate_runtime_security,
)
from backend.app.core.rate_limit import (
    RateLimitMiddleware,
    check_rate_limit,
    reset_rate_limit_state,
)
from backend.app.schemas.user import UserCreate


@pytest.fixture(autouse=True)
def _reset_limiter():
    reset_rate_limit_state()
    yield
    reset_rate_limit_state()


def _build_app() -> FastAPI:
    app = FastAPI()

    @app.post("/api/v1/chat/ask")
    async def ask():
        return {"ok": True}

    @app.post("/api/v1/users/login")
    async def login():
        return {"ok": True}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    app.add_middleware(RateLimitMiddleware)
    return app


def test_rate_limit_blocks_after_threshold(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_CHAT_REQUESTS", "2")
    monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "60")
    reset_rate_limit_state()

    with TestClient(_build_app()) as client:
        first = client.post("/api/v1/chat/ask")
        second = client.post("/api/v1/chat/ask")
        third = client.post("/api/v1/chat/ask")

    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert third.json()["error"]["code"] == "RATE_LIMITED"
    assert int(third.headers["Retry-After"]) >= 1


def test_rate_limit_does_not_touch_health(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "1")
    reset_rate_limit_state()

    with TestClient(_build_app()) as client:
        for _ in range(3):
            response = client.get("/health")
            assert response.status_code == 200


def test_auth_bucket_is_stricter(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "true")
    monkeypatch.setenv("RATE_LIMIT_AUTH_REQUESTS", "1")
    monkeypatch.setenv("RATE_LIMIT_REQUESTS", "100")
    reset_rate_limit_state()

    with TestClient(_build_app()) as client:
        first = client.post("/api/v1/users/login")
        second = client.post("/api/v1/users/login")

    assert first.status_code == 200
    assert second.status_code == 429


def test_rate_limit_can_be_disabled(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_ENABLED", "false")
    reset_rate_limit_state()

    with TestClient(_build_app()) as client:
        for _ in range(5):
            response = client.post("/api/v1/users/login")
            assert response.status_code == 200


def test_sliding_window_recovers_after_window():
    reset_rate_limit_state()

    allowed, _ = check_rate_limit("test", "client", 1, 10, now=100.0)
    blocked, retry_after = check_rate_limit("test", "client", 1, 10, now=105.0)
    allowed_again, _ = check_rate_limit("test", "client", 1, 10, now=111.0)

    assert allowed is True
    assert blocked is False
    assert retry_after == 5
    assert allowed_again is True


def test_parse_cors_origins():
    assert parse_cors_origins(None) == []
    assert parse_cors_origins("") == []
    assert parse_cors_origins(
        "https://rag.example.com, https://admin.example.com/"
    ) == [
        "https://rag.example.com",
        "https://admin.example.com",
    ]

    with pytest.raises(ValueError):
        parse_cors_origins("*")


def test_production_rejects_dev_auth_bypass(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    monkeypatch.setenv("JWT_SECRET_KEY", "x" * 64)

    with pytest.raises(RuntimeError):
        validate_runtime_security()


def test_production_rejects_short_jwt_secret(monkeypatch):
    monkeypatch.setenv("APP_ENV", "production")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "false")
    monkeypatch.setenv("JWT_SECRET_KEY", "short-secret")

    with pytest.raises(RuntimeError):
        validate_runtime_security()


def test_development_allows_bypass(monkeypatch):
    monkeypatch.setenv("APP_ENV", "development")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    monkeypatch.setenv("JWT_SECRET_KEY", "dev-secret")

    validate_runtime_security()


def test_password_policy():
    with pytest.raises(ValidationError):
        UserCreate(
            username="alice",
            email="alice@example.com",
            password="short1",
        )

    with pytest.raises(ValidationError):
        UserCreate(
            username="alice",
            email="alice@example.com",
            password="onlyletterslong",
        )

    with pytest.raises(ValidationError):
        UserCreate(
            username="alice",
            email="alice@example.com",
            password="1234567890123",
        )

    user = UserCreate(
        username="alice",
        email="alice@example.com",
        password="SecurePass123",
    )
    assert user.password == "SecurePass123"

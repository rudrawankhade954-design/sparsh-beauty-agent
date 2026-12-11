"""Minimal frontend/backend separation and origin protection tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.API import chat as chat_routes
from app.Core.config import Settings
from main import app, configure_cors

STATIC_DIR = Path(__file__).resolve().parents[2] / "static"


def test_origins_are_parsed_as_exact_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "CORS_ALLOWED_ORIGINS",
        " https://demo.example.com/ , http://127.0.0.1:8020 , ",
    )

    assert Settings().cors_allowed_origins == (
        "https://demo.example.com",
        "http://127.0.0.1:8020",
    )


def test_cors_allows_only_the_configured_origin() -> None:
    scoped = FastAPI()
    configure_cors(scoped, ["https://allowed.example"])

    @scoped.get("/ping")
    def ping() -> dict[str, str]:
        return {"ok": "yes"}

    client = TestClient(scoped)

    allowed = client.get("/ping", headers={"Origin": "https://allowed.example"})
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://allowed.example"

    denied = client.get("/ping", headers={"Origin": "https://other.example"})
    assert denied.status_code == 200
    assert "access-control-allow-origin" not in denied.headers

    preflight = client.options(
        "/ping",
        headers={
            "Origin": "https://other.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 400


def test_websocket_accepts_an_allowed_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        chat_routes,
        "settings",
        SimpleNamespace(cors_allowed_origins=("https://allowed.example",)),
    )

    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/ws-allowed", headers={"Origin": "https://allowed.example"}
        ) as socket:
            socket.send_json({"client_id": "ws-allowed", "message": "Hello"})
            data = socket.receive_json()

    assert data["response"]
    assert data["client_id"] == "ws-allowed"


def test_websocket_rejects_an_unapproved_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        chat_routes,
        "settings",
        SimpleNamespace(cors_allowed_origins=("https://allowed.example",)),
    )

    with TestClient(app) as client:
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(
                "/ws/ws-denied", headers={"Origin": "https://other.example"}
            ):
                pass

    assert exc.value.code == 1008


def test_empty_origin_list_keeps_local_websocket_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        chat_routes, "settings", SimpleNamespace(cors_allowed_origins=())
    )

    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/ws-local", headers={"Origin": "http://127.0.0.1:8020"}
        ) as socket:
            socket.send_json({"client_id": "ws-local", "message": "Hello"})
            data = socket.receive_json()

    assert data["response"]


def test_frontend_uses_configurable_backend_urls() -> None:
    client = TestClient(app)
    config = client.get("/static/config.js").text
    script = client.get("/static/app.js").text

    assert 'apiBaseUrl: ""' in config
    assert 'wsBaseUrl: ""' in config
    assert "SPARSH_BEAUTY_CONFIG" in config

    assert "CONFIG.apiBaseUrl" in script
    assert "CONFIG.wsBaseUrl" in script
    assert 'apiUrl("/chat/send")' in script
    assert 'apiUrl("/chat/start")' in script
    assert 'apiUrl("/chat/history/"' in script
    assert 'fetch("/chat/' not in script
    assert "location.host" in script


def test_groq_credentials_are_absent_from_all_frontend_assets() -> None:
    for path in STATIC_DIR.iterdir():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8").casefold()
        assert "groq_api_key" not in text
        assert "api.groq.com" not in text
        assert "bearer " not in text


"""HTTP, static asset and WebSocket API tests."""

from __future__ import annotations

import re
from uuid import uuid4

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_root_serves_chat_html() -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert 'id="messageInput"' in response.text
    assert 'id="sendButton"' in response.text
    assert "temporary in-memory chat" in response.text
    assert "is written to disk" in response.text
    assert "Sparsh Beauty" in response.text


def test_health_is_json_and_reports_modes() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["framework"] == "FastAPI"
    assert data["business"] == "Sparsh Beauty"
    assert data["ai_provider_mode"] == "mock"
    assert data["whatsapp_status"] == "disconnected"
    assert data["storage_mode"] == "in_memory"
    assert data["customer_data_written_to_disk"] is False


def test_whatsapp_status_is_disconnected() -> None:
    data = client.get("/whatsapp/status").json()
    assert data["connected"] is False
    assert data["status"] == "disconnected"
    assert data["phone_number"] is None


def test_post_send_and_history() -> None:
    client_id = "api_" + uuid4().hex
    sent = client.post(
        "/chat/send",
        json={
            "client_id": client_id,
            "message": "I'd like a facial at home in Khar West on Saturday morning",
        },
    )
    assert sent.status_code == 200
    assert "cannot" in sent.json()["response"].casefold()
    assert sent.json()["context"]["service"] == "Facial"

    history = client.get(f"/chat/history/{client_id}").json()
    roles = [message["role"] for message in history["messages"]]
    assert roles[-2:] == ["user", "assistant"]
    assert history["context"]["place"] == "home service"
    assert "Khar West" in history["context"]["location"]


def test_chat_start_resets() -> None:
    client_id = "api_" + uuid4().hex
    client.post(
        "/chat/send", json={"client_id": client_id, "message": "Hello there"}
    )
    client.post("/chat/start", json={"client_id": client_id})

    history = client.get(f"/chat/history/{client_id}").json()
    assert len(history["messages"]) == 1
    assert "New conversation started" in history["messages"][0]["text"]


def test_websocket_round_trip() -> None:
    client_id = "ws_" + uuid4().hex
    with client.websocket_connect(f"/ws/{client_id}") as websocket:
        websocket.send_json({"client_id": client_id, "message": "Hello"})
        data = websocket.receive_json()

    assert "response" in data
    assert "Sparsh Beauty" in data["response"]
    assert data["provider_mode"] == "mock"
    assert data["whatsapp_status"] == "disconnected"


def test_initial_welcome_message_is_short_professional_and_disclaimed() -> None:
    script = client.get("/static/app.js").text
    start = "Hello! I'm the AI assistant for Sparsh Beauty."

    assert "Assalamu alaikum" not in script
    match = re.search(r'"' + re.escape(start) + r'.*?"', script)
    assert match, "initial welcome message was not found in app.js"

    message = match.group(0)[1:-1]
    lowered = message.casefold()
    assert message.startswith(start)
    for term in ("live prices", "availability", "bookings", "payments"):
        assert term in lowered
    assert "not connected or confirmed" in lowered

    sentences = [part for part in re.split(r"[.!?]+(?:\s|$)", message) if part]
    assert 2 <= len(sentences) <= 3


def test_frontend_uses_dynamic_urls_and_uuid_sessions() -> None:
    script = client.get("/static/app.js").text
    assert "crypto.randomUUID()" in script
    assert "sessionStorage" in script
    assert "location.host" in script
    assert "navigator.userName" not in script
    assert "TRAVEL29" not in script
    assert "JAS" not in script


def test_frontend_and_backend_contain_no_other_business_branding() -> None:
    assets = "\n".join(
        client.get(path).text
        for path in ("/", "/static/app.js", "/static/config.js", "/static/index.html")
    )
    lowered = assets.casefold()

    for term in (
        "fantasy world",
        "tim potter",
        "jas hajj",
        "jashajjumrah",
        "travel29",
        "makkah-haj",
        "tap2tour",
        "pune",
    ):
        assert term not in lowered


def test_frontend_discloses_mock_mode_instead_of_claiming_ai() -> None:
    html = client.get("/").text
    script = client.get("/static/app.js").text

    assert 'id="providerModeNotice"' in html
    assert "Mock demo mode" in script
    assert "AI connected" in script
    assert "no AI model is connected" in script

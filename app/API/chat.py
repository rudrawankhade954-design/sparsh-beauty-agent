"""HTTP and WebSocket chat endpoints for the demo."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from app.Core.config import settings
from app.Services.conversation_engine import SparshBeautyConversationEngine

router = APIRouter()
engine = SparshBeautyConversationEngine()


class ChatRequest(BaseModel):
    client_id: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=4000)


class ClientRequest(BaseModel):
    client_id: str = Field(min_length=1, max_length=200)


@router.post("/chat/send")
def chat_send(payload: ChatRequest) -> dict[str, Any]:
    return engine.handle(payload.client_id, payload.message)


@router.post("/chat/start")
def chat_start(payload: ClientRequest) -> dict[str, Any]:
    return engine.start_new(payload.client_id)


@router.get("/chat/history/{client_id}")
def chat_history(client_id: str) -> dict[str, Any]:
    return engine.get_history(client_id)


def _origin_allowed(websocket: WebSocket) -> bool:
    """Minimal origin protection for this short private demonstration.

    An empty allow-list preserves the local same-origin demo. This is not
    visitor authentication; a configured list accepts only exact origins.
    """
    allowed = settings.cors_allowed_origins
    if not allowed:
        return True
    return websocket.headers.get("origin") in allowed


@router.websocket("/ws/{client_id}")
async def chat_ws(websocket: WebSocket, client_id: str) -> None:
    if not _origin_allowed(websocket):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                data: Any = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_json({"error": "Invalid JSON payload"})
                continue

            if not isinstance(data, dict):
                await websocket.send_json({"error": "Payload must be an object"})
                continue

            incoming_id = str(data.get("client_id") or client_id).strip()
            message = str(data.get("message") or "").strip()

            try:
                result = await asyncio.to_thread(engine.handle, incoming_id, message)
            except ValueError as exc:
                await websocket.send_json({"error": str(exc)})
                continue

            payload = {
                "client_id": result["client_id"],
                "response": result["response"],
                "state": result["state"],
                "intent": result["intent"],
                "context": result["context"],
                "provider_mode": result["provider_mode"],
                "provider_status": result["provider_status"],
                "provider_label": result["provider_label"],
                "provider_message": result["provider_message"],
                "whatsapp_status": result["whatsapp_status"],
            }
            if "error" in result:
                payload["error"] = result["error"]
            await websocket.send_json(payload)
    except WebSocketDisconnect:
        return


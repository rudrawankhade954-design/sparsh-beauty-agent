"""Temporary in-memory conversation state for the local demo.

This module deliberately has no database, file, or network writes. Customer
messages exist only in process memory and disappear when the app stops.
"""

from __future__ import annotations

import threading
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

MAX_MESSAGES_PER_CLIENT = 100


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InMemoryConversationStore:
    """Process-local conversation store keyed by browser client ID."""

    def __init__(self) -> None:
        self._conversations: dict[str, dict[str, Any]] = {}
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._lock = threading.RLock()

    def create_conversation(self, client_id: str) -> dict[str, Any]:
        with self._lock:
            conversation = self._conversations.get(client_id)
            if conversation is None:
                now = _now()
                conversation = {
                    "client_id": client_id,
                    "state": "initial",
                    "context": {},
                    "created_at": now,
                    "updated_at": now,
                }
                self._conversations[client_id] = conversation
                self._messages.setdefault(client_id, [])
            return deepcopy(conversation)

    def get_conversation(self, client_id: str) -> dict[str, Any] | None:
        with self._lock:
            conversation = self._conversations.get(client_id)
            return deepcopy(conversation) if conversation is not None else None

    def save_conversation(
        self, client_id: str, state: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        with self._lock:
            conversation = self.create_conversation(client_id)
            conversation["state"] = state
            conversation["context"] = deepcopy(context or {})
            conversation["updated_at"] = _now()
            self._conversations[client_id] = conversation
            return deepcopy(conversation)

    def add_message(self, client_id: str, role: str, text: str) -> None:
        with self._lock:
            self.create_conversation(client_id)
            self._messages.setdefault(client_id, []).append(
                {"role": role, "text": text, "created_at": _now()}
            )
            messages = self._messages[client_id]
            if len(messages) > MAX_MESSAGES_PER_CLIENT:
                del messages[: len(messages) - MAX_MESSAGES_PER_CLIENT]

    def get_messages(self, client_id: str, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            messages = self._messages.get(client_id, [])
            return deepcopy(messages[-limit:])

    def reset_conversation(self, client_id: str) -> None:
        with self._lock:
            self._conversations.pop(client_id, None)
            self._messages.pop(client_id, None)

    def list_client_ids(self) -> list[str]:
        with self._lock:
            ordered = sorted(
                self._conversations.values(),
                key=lambda item: item.get("updated_at", ""),
                reverse=True,
            )
            return [str(item.get("client_id", "")) for item in ordered]

    def clear(self) -> None:
        """Drop all temporary state; useful in tests."""
        with self._lock:
            self._conversations.clear()
            self._messages.clear()

    @property
    def client_count(self) -> int:
        with self._lock:
            return len(self._conversations)


store = InMemoryConversationStore()

"""In-memory store behaviour and client isolation."""

from __future__ import annotations

from app.Core.memory_store import MAX_MESSAGES_PER_CLIENT, InMemoryConversationStore


def test_conversations_are_isolated_by_client_id() -> None:
    store = InMemoryConversationStore()
    store.add_message("client-a", "user", "Facial appointment")
    store.add_message("client-b", "user", "Bridal makeup")

    assert [m["text"] for m in store.get_messages("client-a")] == ["Facial appointment"]
    assert [m["text"] for m in store.get_messages("client-b")] == ["Bridal makeup"]


def test_reset_removes_context_and_history() -> None:
    store = InMemoryConversationStore()
    store.add_message("client", "user", "Hello")
    store.save_conversation("client", "enquiring", {"service": "Facial"})

    store.reset_conversation("client")

    assert store.get_messages("client") == []
    assert store.get_conversation("client") is None


def test_message_history_is_bounded() -> None:
    store = InMemoryConversationStore()
    for index in range(MAX_MESSAGES_PER_CLIENT + 15):
        store.add_message("client", "user", f"message {index}")

    messages = store.get_messages("client", limit=10_000)
    assert len(messages) == MAX_MESSAGES_PER_CLIENT
    assert messages[-1]["text"] == f"message {MAX_MESSAGES_PER_CLIENT + 14}"


def test_returned_messages_are_copies() -> None:
    store = InMemoryConversationStore()
    store.add_message("client", "user", "Hello")

    snapshot = store.get_messages("client")
    snapshot[0]["text"] = "tampered"

    assert store.get_messages("client")[0]["text"] == "Hello"


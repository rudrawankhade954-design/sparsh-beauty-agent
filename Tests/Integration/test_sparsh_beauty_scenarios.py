from __future__ import annotations

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.conversation_engine import SparshBeautyConversationEngine


@pytest.fixture
def engine() -> SparshBeautyConversationEngine:
    return SparshBeautyConversationEngine(store=InMemoryConversationStore())


def test_new_conversation_resets_history_and_reports_whatsapp_disconnected(engine) -> None:
    engine.handle("c1", "I'd like a facial on Saturday")
    result = engine.start_new("c1")

    assert result["status"] == "started"
    assert result["whatsapp_status"] == "disconnected"
    history = engine.get_history("c1")
    assert [message["role"] for message in history["messages"]] == ["assistant"]
    assert engine.get_history("c1")["context"] == {}


def test_official_contact_details_are_shared_with_prototype_caveat(engine) -> None:
    result = engine.handle("c2", "What is your phone number?")

    assert "+91 87798 63338" in result["response"]
    assert "prototype" in result["response"].casefold()


def test_location_uses_official_address_with_caveat(engine) -> None:
    result = engine.handle("c3", "Where are you located?")

    assert "Chakki Galli" in result["response"]
    assert "Khar West" in result["response"]
    assert "confirm" in result["response"].casefold()


def test_opening_hours_have_caveat(engine) -> None:
    result = engine.handle("c4", "What time are you open?")

    response = result["response"].casefold()
    assert "10 am to 9 pm" in response
    assert "confirm" in response


def test_pricing_uses_listed_packages_and_never_invents(engine) -> None:
    result = engine.handle("c5", "How much is the Gold Radiance package?")

    response = result["response"].casefold()
    assert "rs. 1,999" in response
    assert "website" in response or "confirm" in response
    assert "booking is confirmed" not in response


def test_handoff_request_gets_truthful_limitation(engine) -> None:
    result = engine.handle("c6", "Can you connect me to a human agent?")

    response = result["response"].casefold()
    assert "cannot transfer" in response or "can't transfer" in response
    assert "+91 87798 63338" in result["response"]
    assert "someone will call" not in response


def test_context_is_retained_for_one_client(engine) -> None:
    engine.handle("c7", "I'd like a facial on Saturday")
    result = engine.handle("c7", "At home in Khar West")

    response = result["response"].casefold()
    assert "facial" in response
    assert "saturday" in response
    assert "khar west" in response

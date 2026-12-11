"""Regression tests for conversation-first Groq requests.

All Groq calls are mocked; no API credits are spent. They prove that recent
in-memory messages reach the model with the right roles and order, while
Sparsh Beauty business claims remain protected.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import (
    AIProvider,
    MAX_CONVERSATION_CHARS,
    MAX_CONVERSATION_MESSAGES,
    GroqAIProvider,
)
from app.Services.conversation_engine import SparshBeautyConversationEngine
from app.Services.knowledge import load_knowledge

TEST_KEY = "conversation-test-key-not-a-real-secret"
TEST_MODEL = "conversation-test-model"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def completion(text: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text}}]}
    ).encode("utf-8")


def engine_replying(
    *replies: str,
) -> tuple[SparshBeautyConversationEngine, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    remaining = list(replies)

    def transport(url: str, headers: dict[str, str], payload: bytes, timeout: float):
        calls.append({"url": url, "payload": json.loads(payload.decode("utf-8"))})
        text = remaining.pop(0) if remaining else "Noted."
        return 200, completion(text)

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=transport,
        sleep_func=lambda _delay: None,
    )
    engine = SparshBeautyConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )
    return engine, calls


def conversation_turns(payload: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        (message["role"], message["content"])
        for message in payload["messages"]
        if message["role"] in ("user", "assistant")
    ]


def supplementary_context(payload: dict[str, Any]) -> str:
    return "\n".join(
        message["content"]
        for message in payload["messages"]
        if message["role"] == "system"
        and "Supplementary customer-provided" in message["content"]
    )


def test_previous_customer_messages_are_included_in_groq_request() -> None:
    engine, calls = engine_replying("Noted.", "Noted.")
    engine.handle("history-customer", "I'd like a facial on Saturday")
    engine.handle("history-customer", "At home in Khar West")

    turns = conversation_turns(calls[-1]["payload"])

    assert ("user", "I'd like a facial on Saturday") in turns
    assert ("user", "At home in Khar West") in turns


def test_previous_assistant_messages_use_the_assistant_role() -> None:
    first_reply = "A facial is a good option for a special occasion."
    engine, calls = engine_replying(first_reply, "Noted.")
    engine.handle("history-assistant", "I'd like a facial on Saturday")
    engine.handle("history-assistant", "What would suit a wedding?")

    turns = conversation_turns(calls[-1]["payload"])

    assert ("assistant", first_reply) in turns
    assert not any(role == "system" for role, _ in turns)


def test_conversation_history_keeps_chronological_order() -> None:
    engine, calls = engine_replying(
        "Got it.", "Saturday works as a preference.", "Noted."
    )
    engine.handle("history-order", "I'd like a facial on Saturday")
    engine.handle("history-order", "At home in Khar West")
    engine.handle("history-order", "My budget is £3,000.")

    assert conversation_turns(calls[-1]["payload"]) == [
        ("user", "I'd like a facial on Saturday"),
        ("assistant", "Got it."),
        ("user", "At home in Khar West"),
        ("assistant", "Saturday works as a preference."),
        ("user", "My budget is £3,000."),
    ]


def test_current_message_is_included_exactly_once() -> None:
    current = "Actually, change the budget to £4,000."
    engine, calls = engine_replying("Noted.")
    engine.handle("current-once", current)

    contents = [message["content"] for message in calls[0]["payload"]["messages"]]

    assert contents.count(current) == 1
    assert "Customer message:" not in "\n".join(contents)


def test_budget_from_earlier_message_is_available_to_groq() -> None:
    reply = "You mentioned £3,000 earlier."
    engine, calls = engine_replying("Noted.", "What date suits you?", reply)
    engine.handle("memory-budget", "My budget is £3,000")
    engine.handle("memory-budget", "I'm flexible on the date")
    result = engine.handle("memory-budget", "Do you remember my budget?")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply
    turns = conversation_turns(calls[-1]["payload"])
    assert ("user", "My budget is £3,000") in turns
    assert "£3,000" in supplementary_context(calls[-1]["payload"])


def test_service_date_and_time_are_available_to_groq() -> None:
    reply = "You mentioned a facial on Saturday at 11am at home in Khar West."
    engine, calls = engine_replying("Noted.", "Noted.", reply)
    engine.handle("memory-details", "I'd like a facial on Saturday.")
    engine.handle("memory-details", "At 11am, at home in Khar West.")
    result = engine.handle(
        "memory-details",
        "What service and time did I mention, and where?",
    )

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply
    contents = [text for _, text in conversation_turns(calls[-1]["payload"])]
    assert "I'd like a facial on Saturday." in contents
    assert "At 11am, at home in Khar West." in contents
    history = engine.get_history("memory-details")
    assert history["context"]["service"] == "Facial"
    assert history["context"]["date"] == "Saturday"
    assert history["context"]["time"] == "11am"
    assert history["context"]["place"] == "home service"


def test_customer_correction_updates_latest_understanding() -> None:
    engine, calls = engine_replying(
        "Noted your £3,000 budget.", "I've updated your budget to £4,000."
    )
    engine.handle("correction", "My budget is £3,000 for the facial.")
    result = engine.handle("correction", "Actually, change the budget to £4,000.")

    assert result["provider_status"] == "groq_ready"
    assert engine.get_history("correction")["context"]["budget"] == "£4,000"
    turns = conversation_turns(calls[-1]["payload"])
    old_index = turns.index(("user", "My budget is £3,000 for the facial."))
    new_index = turns.index(("user", "Actually, change the budget to £4,000."))
    assert old_index < new_index
    context = supplementary_context(calls[-1]["payload"])
    assert "£4,000" in context
    assert "£3,000" not in context


def test_general_questions_are_allowed() -> None:
    system_prompt = GroqAIProvider._system_prompt(load_knowledge())
    assert "General beauty questions are welcome" in system_prompt
    assert "Do not use outside knowledge" not in system_prompt
    assert "cannot perform a live check" in system_prompt

    reply = (
        "For dry skin in winter, a gentle cleanser and a richer moisturiser often "
        "help. I can't perform a live check for current prices or availability. "
        "What date are you considering?"
    )
    engine, _calls = engine_replying(reply)
    result = engine.handle("general", "What helps with dry skin in winter?")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply


def test_general_advice_is_distinguished_from_business_facts() -> None:
    system_prompt = GroqAIProvider._system_prompt(load_knowledge())
    assert (
        "Clearly separate general guidance from confirmed business information"
        in system_prompt
    )
    assert "not verified business facts" in system_prompt

    reply = "Those are general beauty ideas, not a confirmed Sparsh Beauty offering."
    engine, _calls = engine_replying(reply)
    result = engine.handle("general-boundary", "Is a head massage included?")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == reply


def test_business_prices_and_availability_remain_protected() -> None:
    engine, _calls = engine_replying(
        "Sparsh Beauty Gold Radiance package is available at £1,111."
    )
    result = engine.handle("business-safe", "Do you have a Gold Radiance package?")

    assert result["provider_status"] == "groq_guardrail"
    assert "£1,111" not in result["response"]
    assert "available at" not in result["response"].casefold()


def test_messages_from_separate_clients_never_mix() -> None:
    engine, calls = engine_replying("Noted.", "Noted.")
    engine.handle("client-a", "My budget is £3,000 for a facial.")
    engine.handle("client-b", "I'd like bridal makeup in June for a wedding.")

    turns = conversation_turns(calls[-1]["payload"])
    combined = "\n".join(text for _, text in turns)

    assert "£3,000" not in combined
    assert "facial" not in combined.casefold()
    assert "I'd like bridal makeup in June for a wedding." in combined
    assert "budget" not in engine.get_history("client-b")["context"]


def test_history_and_request_size_are_bounded() -> None:
    engine, calls = engine_replying(*(["Noted."] * 35))
    for index in range(35):
        engine.handle("bounded", f"Message number {index} about beauty details")

    turns = conversation_turns(calls[-1]["payload"])

    assert len(turns) <= MAX_CONVERSATION_MESSAGES
    assert sum(len(text) for _, text in turns) <= MAX_CONVERSATION_CHARS
    assert ("user", "Message number 34 about beauty details") in turns
    assert ("user", "Message number 0 about beauty details") not in turns


def test_new_chat_starts_with_empty_conversation_memory() -> None:
    engine, calls = engine_replying(
        "Noted your facial and £3,000 budget.", "How can I help with your beauty services?"
    )
    engine.handle("fresh", "My budget is £3,000 for a facial.")
    engine.start_new("fresh")
    result = engine.handle("fresh", "What did I mention before?")

    assert result["provider_status"] == "groq_ready"
    turns = conversation_turns(calls[-1]["payload"])
    assert turns == [
        ("assistant", AIProvider.NEW_CONVERSATION_MESSAGE),
        ("user", "What did I mention before?"),
    ]
    memory_text = "\n".join(text for _, text in turns)
    assert "£3,000" not in memory_text
    assert "facial" not in memory_text.casefold()
    assert engine.get_history("fresh")["context"] == {}


def test_no_customer_conversation_data_is_written_to_disk() -> None:
    engine, calls = engine_replying("Noted.")
    marker = "CustomerTrace" + uuid4().hex
    engine.handle("disk-check", f"My budget is £43210 for {marker}")

    assert marker in json.dumps(calls[0]["payload"], ensure_ascii=False)
    assert list(PROJECT_ROOT.rglob("*.db")) == []
    assert list(PROJECT_ROOT.rglob("*transcript*")) == []
    assert list(PROJECT_ROOT.rglob("*backup*")) == []

    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if ".pytest_cache" in path.parts or path.name.startswith(".env"):
            continue
        if path.suffix.lower() in {".pyc", ".pyo"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        assert marker not in text


def test_safe_fallback_retains_service_date_and_place() -> None:
    engine, _calls = engine_replying("Your appointment is confirmed.")
    result = engine.handle(
        "fallback-details",
        "My budget is £3,000 for a facial at home in Khar West on Saturday at 11am.",
    )

    assert result["provider_status"] == "groq_guardrail"
    lowered = result["response"].casefold()
    for detail in ("£3,000", "facial", "saturday", "11am", "khar west"):
        assert detail in lowered
    assert "appointment is confirmed" not in lowered

"""Tests for the optional Groq provider using only mocked API responses."""

from __future__ import annotations

import json
import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.Core.config import settings
from app.Core.memory_store import InMemoryConversationStore
from app.Models.business import BusinessProfile
from app.Services.ai_provider import (
    GROQ_BASE_URL,
    AuthenticationError,
    GroqAIProvider,
    MockAIProvider,
    ModelNotFoundError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    RateLimitError,
    UnsafeResponseError,
    create_provider,
    describe_provider,
)
from app.Services.conversation_engine import SparshBeautyConversationEngine
from app.Services.knowledge import load_knowledge
from main import app

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_KEY = "unit-test-key-not-a-real-secret"
TEST_MODEL = "unit-test-model"


def config_with(**overrides: Any):
    values = {
        "ai_provider_mode": "groq",
        "groq_api_key": TEST_KEY,
        "groq_model": TEST_MODEL,
    }
    values.update(overrides)
    return replace(settings, **values)


def completion(text: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text}}]}
    ).encode("utf-8")


def make_transport(status: int, body: bytes = b"") -> tuple[Any, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def transport(url: str, headers: dict[str, str], payload: bytes, timeout: float):
        calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": json.loads(payload.decode("utf-8")),
                "timeout": timeout,
            }
        )
        return status, body

    return transport, calls


def make_provider(
    status: int = 200,
    body: bytes = b"",
    *,
    api_key: str = TEST_KEY,
    max_attempts: int = 2,
    sleeps: list[float] | None = None,
) -> tuple[GroqAIProvider, list[dict[str, Any]]]:
    transport, calls = make_transport(status, body)
    provider = GroqAIProvider(
        api_key=api_key,
        model=TEST_MODEL,
        transport=transport,
        max_attempts=max_attempts,
        sleep_func=(sleeps.append if sleeps is not None else (lambda _delay: None)),
    )
    return provider, calls


def ask(provider: GroqAIProvider, message: str = "I'd like a facial in December") -> str:
    profile: BusinessProfile = load_knowledge()
    return provider.generate(
        message=message,
        intent="appointment",
        context={"service": "Facial", "date": "December"},
        profile=profile,
        state="collecting_details",
        history=[{"role": "user", "text": message}],
    )


def test_mock_is_default_without_groq_configuration() -> None:
    cfg = config_with(ai_provider_mode="mock", groq_api_key="", groq_model="")
    status = describe_provider(cfg)

    assert status.effective_mode == "mock"
    assert status.status == "mock"
    assert status.label == "Mock mode"
    assert status.configured is False
    assert isinstance(create_provider(cfg), MockAIProvider)


def test_groq_configuration_is_detected_when_present() -> None:
    cfg = config_with()
    status = describe_provider(cfg)

    assert status.effective_mode == "groq"
    assert status.status == "groq_ready"
    assert status.label == "Groq AI mode"
    assert status.configured is True

    provider = create_provider(cfg)
    assert isinstance(provider, GroqAIProvider)
    assert TEST_KEY not in repr(cfg)
    assert TEST_KEY not in repr(provider)


def test_auto_mode_uses_groq_only_when_configured() -> None:
    configured = describe_provider(config_with(ai_provider_mode="auto"))
    unconfigured = describe_provider(
        config_with(ai_provider_mode="auto", groq_api_key="", groq_model="")
    )

    assert configured.effective_mode == "groq"
    assert unconfigured.effective_mode == "mock"
    assert unconfigured.status == "mock"


def test_missing_api_key_stays_in_mock_mode_honestly() -> None:
    cfg = config_with(groq_api_key="", groq_model=TEST_MODEL)
    status = describe_provider(cfg)

    assert status.effective_mode == "mock"
    assert status.status == "groq_not_configured"
    assert "Groq not configured" in status.label
    assert "GROQ_API_KEY" in status.message
    assert isinstance(create_provider(cfg), MockAIProvider)


def test_missing_model_stays_in_mock_mode_honestly() -> None:
    cfg = config_with(groq_api_key=TEST_KEY, groq_model="")
    status = describe_provider(cfg)

    assert status.effective_mode == "mock"
    assert status.status == "groq_not_configured"
    assert "GROQ_MODEL" in status.message


def test_invalid_api_key_error_never_contains_the_key() -> None:
    provider, calls = make_provider(status=401)

    with pytest.raises(AuthenticationError) as exc:
        ask(provider)

    assert len(calls) == 1
    assert TEST_KEY not in str(exc.value)
    assert TEST_KEY not in exc.value.safe_message
    assert "authentication failed" in exc.value.safe_message.casefold()


def test_unavailable_model_reports_an_actionable_error() -> None:
    provider, calls = make_provider(status=404)

    with pytest.raises(ModelNotFoundError) as exc:
        ask(provider)

    assert len(calls) == 1
    assert "GROQ_MODEL" in exc.value.safe_message
    assert TEST_KEY not in exc.value.safe_message


def test_rate_limit_is_retried_bounded_then_reported() -> None:
    sleeps: list[float] = []
    provider, calls = make_provider(status=429, sleeps=sleeps)

    with pytest.raises(RateLimitError):
        ask(provider)

    assert len(calls) == 2
    assert sleeps == [2.0]
    assert calls[0]["headers"]["Authorization"] == "Bearer " + TEST_KEY


def test_timeout_and_network_failure_are_reported() -> None:
    attempts: list[int] = []

    def timeout_transport(url, headers, payload, timeout):
        attempts.append(1)
        raise TimeoutError("simulated timeout")

    timeout_provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=timeout_transport,
        max_attempts=2,
        sleep_func=lambda _delay: None,
    )
    with pytest.raises(ProviderTimeoutError):
        ask(timeout_provider)
    assert len(attempts) == 2

    network_attempts: list[int] = []

    def network_transport(url, headers, payload, timeout):
        network_attempts.append(1)
        raise OSError("simulated network failure")

    network_provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=network_transport,
        max_attempts=2,
        sleep_func=lambda _delay: None,
    )
    with pytest.raises(ProviderUnavailableError):
        ask(network_provider)
    assert len(network_attempts) == 2


def test_provider_errors_do_not_silently_produce_mock_responses() -> None:
    provider, _calls = make_provider(status=401)
    engine = SparshBeautyConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )

    result = engine.handle("groq-error-client", "Hello")

    assert result["provider_mode"] == "groq"
    assert result["provider_status"] == "groq_error"
    assert result["provider_label"] == "AI provider error"
    assert result["error"] == result["response"]
    assert "authentication failed" in result["response"].casefold()
    assert "Sparsh Beauty" not in result["response"]
    assert (
        engine.get_history("groq-error-client")["messages"][-1]["text"]
        == result["response"]
    )


def test_successful_groq_response_uses_only_trusted_configuration() -> None:
    provider, calls = make_provider(
        status=200,
        body=completion(
            "Which date and time would suit you, and do you prefer parlour or "
            "home service?"
        ),
    )

    response = ask(provider)

    assert response == (
        "Which date and time would suit you, and do you prefer parlour or "
        "home service?"
    )
    assert calls[0]["url"] == GROQ_BASE_URL + "/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer " + TEST_KEY
    assert calls[0]["timeout"] == 15.0

    prompt = json.dumps(calls[0]["payload"], ensure_ascii=False)
    assert "Sparsh Beauty" in prompt
    assert "Facial" in prompt
    assert "December" in prompt
    assert "indicative" in prompt
    assert "GROQ_API_KEY" not in prompt
    assert TEST_KEY not in prompt
    assert "Never invent another phone number" in prompt


@pytest.mark.parametrize(
    "unsafe_output",
    [
        "Your appointment is confirmed and the price is £92,000.",
        "Your payment has been received and your slot is booked.",
        "Slots are available with 20% off.",
        "Your beautician is booked for 9 am.",
    ],
)
def test_model_cannot_invent_prices_or_confirmations(unsafe_output: str) -> None:
    provider, _calls = make_provider(status=200, body=completion(unsafe_output))
    engine = SparshBeautyConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )

    result = engine.handle("unsafe-client", "Can you book it?")

    assert result["provider_status"] == "groq_guardrail"
    assert "£92,000" not in result["response"]
    assert "appointment is confirmed" not in result["response"].casefold()
    assert "payment has been received" not in result["response"].casefold()
    assert "slots are available" not in result["response"].casefold()
    assert "beautician is booked" not in result["response"].casefold()
    assert result["response"]
    assert "unverified claim" not in result["response"].casefold()


def test_model_cannot_offer_live_lookups() -> None:
    offers = [
        "Would you like more details or help checking availability?",
        "I can check the latest appointment slots for you.",
        "Shall I confirm availability for your date?",
        "Do you want me to verify prices for you?",
        "That'll help me check the appointment availability for you.",
    ]

    for unsafe_output in offers:
        provider, _calls = make_provider(status=200, body=completion(unsafe_output))
        engine = SparshBeautyConversationEngine(
            store=InMemoryConversationStore(), provider=provider
        )
        result = engine.handle("live-offer", "Is the Gold Radiance package available?")

        assert result["provider_status"] == "groq_guardrail", unsafe_output
        assert "unverified claim" not in result["response"].casefold()
        assert "help checking availability" not in result["response"].casefold()
        assert "i can check the latest appointment slots" not in result[
            "response"
        ].casefold()


def test_unverified_package_prices_are_rejected() -> None:
    profile = load_knowledge()

    with pytest.raises(UnsafeResponseError):
        GroqAIProvider._validate(
            "A Gold Radiance package costs INR 45,000 per person.", {}, profile
        )

    with pytest.raises(UnsafeResponseError):
        GroqAIProvider._validate(
            "The Gold Radiance package is available at INR 45,000.", {}, profile
        )


def test_listed_package_price_is_allowed_only_with_caveat() -> None:
    profile = load_knowledge()

    allowed = (
        "The website lists Gold Radiance at Rs. 1,999, which is an indicative "
        "listing; Sparsh Beauty confirms the final price."
    )
    assert GroqAIProvider._validate(allowed, {}, profile) == allowed

    with pytest.raises(UnsafeResponseError):
        GroqAIProvider._validate("Gold Radiance costs Rs. 1,999.", {}, profile)


def test_official_phone_numbers_are_allowed_but_invented_numbers_rejected() -> None:
    profile = load_knowledge()

    allowed = "Call +91 87798 63338."
    assert GroqAIProvider._validate(allowed, {}, profile) == allowed

    with pytest.raises(UnsafeResponseError):
        GroqAIProvider._validate("Call +91 99999 00000.", {}, profile)


def test_unicode_spacing_is_normalised_before_validation() -> None:
    raw = completion("Call +91\u202f87798\u202f63338.")

    assert GroqAIProvider._extract_content(raw) == "Call +91 87798 63338."


def test_unexpected_provider_payload_is_a_safe_error() -> None:
    provider, _calls = make_provider(status=200, body=b'{"unexpected":true}')

    with pytest.raises(ProviderError) as exc:
        ask(provider)

    assert "unexpected response" in exc.value.safe_message.casefold()
    assert TEST_KEY not in exc.value.safe_message


def test_credentials_are_absent_from_logs_and_browser_responses(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider, _calls = make_provider(status=401)
    engine = SparshBeautyConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )

    with caplog.at_level(logging.ERROR):
        result = engine.handle("secret-client", "Hello")

    assert TEST_KEY not in json.dumps(result, ensure_ascii=False)
    assert TEST_KEY not in caplog.text

    client = TestClient(app)
    health = client.get("/health").json()
    html = client.get("/").text
    script = client.get("/static/app.js").text

    assert TEST_KEY not in json.dumps(health, ensure_ascii=False)
    assert TEST_KEY not in html
    assert TEST_KEY not in script
    assert "GROQ_API_KEY" not in html
    assert "GROQ_API_KEY" not in script


def test_env_example_contains_placeholders_only_and_gitignore_excludes_secrets() -> None:
    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

    assert "GROQ_API_KEY=" in env_example
    assert "GROQ_MODEL=" in env_example
    assert "AI_PROVIDER_MODE=mock" in env_example
    for line in env_example.splitlines():
        if line.startswith("GROQ_API_KEY="):
            assert line == "GROQ_API_KEY="

    ignored = {line.strip() for line in gitignore.splitlines() if line.strip()}
    assert ".env" in ignored
    assert ".env.*" in ignored
    assert "!.env.example" in ignored
    assert "*.key" in ignored
    assert "*.pem" in ignored


def test_conversation_state_remains_in_memory_only_after_groq_interaction() -> None:
    provider, _calls = make_provider(
        status=200, body=completion("Which date suits you?")
    )
    engine = SparshBeautyConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )

    result = engine.handle("memory-client", "Facial at home in Khar West on Saturday")

    assert result["provider_status"] == "groq_ready"
    assert engine.get_history("memory-client")["context"]["service"] == "Facial"
    assert list(PROJECT_ROOT.rglob("*.db")) == []
    assert list(PROJECT_ROOT.rglob("*transcript*")) == []
    assert list(PROJECT_ROOT.rglob("*backup*")) == []

def test_per_minute_rate_limit_waits_for_the_reset_then_recovers() -> None:
    sleeps: list[float] = []
    calls: list[int] = []

    def transport(url, headers, payload, timeout):
        calls.append(1)
        if len(calls) == 1:
            return 429, b"", {"retry-after": "7.6"}
        body = json.dumps({"choices": [{"message": {"content": "Happy to help."}}]})
        return 200, body.encode("utf-8"), {}

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=transport,
        max_attempts=3,
        sleep_func=sleeps.append,
    )

    assert ask(provider) == "Happy to help."
    assert len(calls) == 2
    assert sleeps and sleeps[0] >= 7.6


def test_exhausted_daily_quota_fails_fast_without_waiting_hours() -> None:
    sleeps: list[float] = []
    calls: list[int] = []

    def transport(url, headers, payload, timeout):
        calls.append(1)
        return 429, b"", {"x-ratelimit-reset-requests": "4h19m12s"}

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=transport,
        max_attempts=4,
        sleep_func=sleeps.append,
    )

    with pytest.raises(RateLimitError):
        ask(provider)
    assert len(calls) == 1
    assert sleeps == []

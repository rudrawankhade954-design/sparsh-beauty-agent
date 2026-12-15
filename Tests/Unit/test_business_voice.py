"""The assistant speaks as the business, never as an outside directory.

Earlier wording in the reference facts ("confirm directly with <business>") and
in the system prompt ("present <business> as a potential provider") made the
model answer as a third party: it offered to "share their contact details" so
the customer could "book directly". These tests protect the fix.
"""

from __future__ import annotations

import pytest

from app.Services.ai_provider import GroqAIProvider, UnsafeResponseError
from app.Services.knowledge import load_knowledge

PROFILE = load_knowledge()
NAME = PROFILE.name


def test_prompt_never_asks_the_customer_to_confirm_with_the_business() -> None:
    prompt = GroqAIProvider._system_prompt(PROFILE).casefold()

    assert f"confirm directly with {NAME.casefold()}" not in prompt
    assert f"confirmed directly with {NAME.casefold()}" not in prompt
    assert f"present {NAME.casefold()} as a potential" not in prompt
    assert "confirmed when the booking is placed" in prompt


def test_prompt_tells_the_assistant_to_speak_as_the_business() -> None:
    prompt = GroqAIProvider._system_prompt(PROFILE).casefold()

    assert "own assistant" in prompt
    assert "share the business's contact details" in prompt


@pytest.mark.parametrize(
    "reply",
    [
        "Would you like me to share their contact details so you can book directly?",
        "You can reach out to {name} to confirm the booking.",
        "{name} can check availability and confirm the final price for you.",
        "Please confirm directly with {name}.",
        "You can contact them directly.",
    ],
)
def test_replies_that_send_the_customer_away_are_rejected(reply: str) -> None:
    with pytest.raises(UnsafeResponseError):
        GroqAIProvider._validate(reply.replace("{name}", NAME), {}, PROFILE)


def test_first_person_help_is_still_accepted() -> None:
    reply = "I've noted your preferred date and time. Which service would you like?"

    assert GroqAIProvider._validate(reply, {}, PROFILE) == reply

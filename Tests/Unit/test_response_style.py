"""Tests for the reply-style filter that removes AI self-disclaimers."""

from __future__ import annotations

from app.Services.response_style import strip_meta_disclaimers


def test_boilerplate_disclaimer_sentence_is_removed() -> None:
    text = (
        "The Gold Facial is listed at \u20b91,499 on the website. "
        "I can use this to shape the enquiry, but I can't check availability, "
        "confirm an appointment, prices or payments here."
    )

    cleaned = strip_meta_disclaimers(text)

    assert cleaned == "The Gold Facial is listed at \u20b91,499 on the website."
    assert "shape the enquiry" not in cleaned


def test_urls_and_decimals_survive_the_filter() -> None:
    text = (
        "The profile is at instagram.com/waggerhouse and the site is "
        "inngoodhand.com. I can't confirm today's slot."
    )

    cleaned = strip_meta_disclaimers(text)

    assert "instagram.com/waggerhouse" in cleaned
    assert "inngoodhand.com" in cleaned
    assert "can't confirm" not in cleaned


def test_useful_action_after_a_disclaimer_is_kept() -> None:
    text = "I cannot confirm today's availability, so please call +91 9820633006 to check."

    cleaned = strip_meta_disclaimers(text)

    assert cleaned == "Please call +91 9820633006 to check."


def test_demo_limitations_are_not_stripped() -> None:
    text = "This prototype cannot take payments. No mock response was substituted."

    assert strip_meta_disclaimers(text) == text

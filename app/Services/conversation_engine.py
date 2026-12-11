"""Conversation engine: intent, context and provenance-safe replies."""

from __future__ import annotations

import re
from typing import Any

from app.Core.memory_store import InMemoryConversationStore
from app.Models.business import BusinessProfile
from app.Services.ai_provider import (
    MAX_CONVERSATION_MESSAGES,
    AIProvider,
    FalseHandoffError,
    ProviderError,
    ProviderStatus,
    UnsafeResponseError,
    create_provider,
    describe_provider,
    status_for_provider,
)
from app.Services.knowledge import load_knowledge

MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

# Service names exactly as the website presents them. Ordered so longer or more
# specific phrases win before shorter ones ("full leg waxing" before "waxing").
SERVICES = (
    ("full leg wax", "Full-leg waxing"),
    ("full leg waxing", "Full-leg waxing"),
    ("full arm wax", "Full-arm waxing"),
    ("full arm waxing", "Full-arm waxing"),
    ("clean up", "Cleanup"),
    ("cleanup", "Cleanup"),
    ("facial", "Facial"),
    ("face pack", "Facial"),
    ("face massage", "Facial"),
    ("waxing", "Waxing"),
    ("wax", "Waxing"),
    ("eyebrow", "Threading"),
    ("eye brow", "Threading"),
    ("upper lip", "Threading"),
    ("threading", "Threading"),
    ("thread", "Threading"),
    ("manicure", "Manicure"),
    ("pedicure", "Pedicure"),
    ("mani pedi", "Manicure & pedicure"),
    ("mani-pedi", "Manicure & pedicure"),
    ("hair colour", "Hair colour"),
    ("hair color", "Hair colour"),
    ("haircut", "Haircut"),
    ("hair cut", "Haircut"),
    ("hair styling", "Hair styling"),
    ("hair style", "Hair styling"),
    ("hair treatment", "Hair treatment"),
    ("hair spa", "Hair treatment"),
    ("keratin", "Hair treatment"),
    ("smoothening", "Hair treatment"),
    ("bridal makeup", "Makeup"),
    ("party makeup", "Makeup"),
    ("makeup", "Makeup"),
    ("make-up", "Makeup"),
    ("head massage", "Massage"),
    ("massage", "Massage"),
)

# Areas named on the website, plus common nearby Mumbai areas so the assistant
# can acknowledge a location without pretending it is inside the service area.
AREAS = (
    ("khar west", "Khar West"),
    ("khar", "Khar"),
    ("santacruz west", "Santacruz West"),
    ("santacruz", "Santacruz"),
    ("bandra west", "Bandra West"),
    ("bandra", "Bandra"),
    ("juhu", "Juhu"),
    ("andheri", "Andheri"),
    ("powai", "Powai"),
    ("worli", "Worli"),
    ("dadar", "Dadar"),
    ("mahim", "Mahim"),
    ("lower parel", "Lower Parel"),
    ("malad", "Malad"),
    ("borivali", "Borivali"),
)

WORD_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

# A request for a person is normal enquiry behaviour; the demo simply cannot
# perform a transfer. Detected before the generic "contact" intent.
HUMAN_ASSISTANCE_RE = re.compile(
    r"\b(?:human|real\s+person|representative|live\s+agent|beautician|advisor|adviser)\b"
    r"|\b(?:speak|talk)\s+(?:to|with)\s+(?:a\s+)?"
    r"(?:human|person|representative|agent|someone|advisor|adviser|beautician)\b"
    r"|\b(?:call|contact|get\s+back\s+to)\s+me\b"
    r"|\bcallback\b",
    re.IGNORECASE,
)

# A pure greeting is handled as a greeting; "Hi, I want a facial" is not.
GREETING_ONLY_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening))"
    r"(?:[\s,.!]*(?:there|sir|madam))?[\s,.!]*$",
    re.IGNORECASE,
)

WEBSITE_RE = re.compile(
    r"\b(?:website|web\s*site|official\s+site|sparsh\s*beauty\.in)\b",
    re.IGNORECASE,
)
HOURS_RE = re.compile(
    r"\b(?:open|opening|closed|close|closing|hours|timings?|what\s+time\s+(?:do\s+you|are\s+you))\b",
    re.IGNORECASE,
)
CONTACT_RE = re.compile(
    r"\b(?:phone|telephone|contact|whatsapp|email|e-mail|number)\b|\bcall\b",
    re.IGNORECASE,
)
LOCATION_RE = re.compile(
    r"\b(?:address|located|location|where\s+are\s+you|your\s+(?:parlour|salon|shop)|"
    r"parlour\s+address|salon\s+address|khar\s+west|chakki\s+galli|ram\s+mandir)\b",
    re.IGNORECASE,
)
APPOINTMENT_RE = re.compile(
    r"\b(?:appointment|appointments|book|booking|booked|reserve|reservation|"
    r"slot|slots|schedule|availability|available\s+(?:time|slot)|"
    r"can\s+i\s+(?:come|visit|get|have)|come\s+in|walk[-\s]?in)\b",
    re.IGNORECASE,
)
HOME_SERVICE_RE = re.compile(
    r"\b(?:home\s+service|home\s+services|at\s+home|doorstep|door\s+step|"
    r"home\s+visit|house\s+call|come\s+home|beautician\s+at\s+home)\b",
    re.IGNORECASE,
)
PAYMENT_RE = re.compile(
    r"\b(?:pay|payment|payments|deposit|deposits|balance|upi|gpay|google\s+pay|"
    r"phonepe|card\s+payment|cash|online\s+payment)\b",
    re.IGNORECASE,
)
POLICY_RE = re.compile(
    r"\b(?:cancel|cancellation|reschedule|rescheduling|refund|refunds|terms|"
    r"conditions|policy|policies|amend|amendment)\b",
    re.IGNORECASE,
)
OFFERS_RE = re.compile(
    r"\b(?:offer|offers|deal|deals|special|discount|discounts|promotion|"
    r"promotions|coupon|combo)\b",
    re.IGNORECASE,
)
PRICING_RE = re.compile(
    r"\b(?:price|prices|pricing|cost|costs|charge|charges|rate|rates|fees?|"
    r"how\s+much|kitna)\b",
    re.IGNORECASE,
)
PACKAGE_RE = re.compile(
    r"\b(?:package|packages|silver\s+glow|gold\s+radiance|platinum\s+luxury)\b",
    re.IGNORECASE,
)

# A budget is customer-provided information. Capture it without assuming a
# currency: an explicit symbol is recorded, otherwise the currency is "unclear".
BUDGET_RE = re.compile(
    r"(?:budget|around|under|within|upto|up\s+to|spend)\b"
    r"(?:\s+(?:of|is|about|around|approximately|roughly|near|at|under|within|"
    r"upto|up\s+to|less\s+than))?\s*"
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)?\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

# An explicit currency figure stated by the customer is also their own
# information, even when they did not use the word "budget".
EXPLICIT_AMOUNT_RE = re.compile(
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

CLOCK_RE = re.compile(
    r"\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<period>am|pm)\b"
    r"|\b(?P<hour24>\d{1,2}):(?P<minute24>\d{2})\b",
    re.IGNORECASE,
)
PART_OF_DAY_RE = re.compile(
    r"\b(morning|afternoon|evening|noon|midday|night)\b", re.IGNORECASE
)

NAME_RE = re.compile(
    r"\b(?:my\s+name\s+is|name\s+is|this\s+is|i\s+am|i['’]m)\s+"
    r"(?P<name>[A-Z][A-Za-z'’-]{1,30}(?:\s+[A-Z][A-Za-z'’-]{1,30})?)\b"
)

OCCASIONS = (
    ("bridal", "bridal"),
    ("bride", "bridal"),
    ("wedding", "wedding"),
    ("engagement", "engagement"),
    ("reception", "reception"),
    ("birthday", "birthday"),
    ("anniversary", "anniversary"),
    ("party", "party"),
    ("festival", "festival"),
    ("festive", "festival"),
    ("function", "function"),
)

SERVICE_AREA_LABELS = ("Khar West", "Santacruz West", "Bandra West")

_CURRENCY_SYMBOLS = {
    "£": "£",
    "gbp": "£",
    "$": "$",
    "usd": "$",
    "€": "€",
    "eur": "€",
    "₹": "₹",
    "rs": "₹",
    "inr": "₹",
}


def _currency_symbol(raw: str | None) -> str:
    if not raw:
        return ""
    return _CURRENCY_SYMBOLS.get(raw.strip().casefold().rstrip("."), "")


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _match_service(lower: str) -> str | None:
    found: list[tuple[int, str]] = []
    for term, label in SERVICES:
        match = re.search(rf"\b{re.escape(term)}s?\b", lower)
        if match:
            found.append((match.start(), label))
    if not found:
        return None
    ordered: list[str] = []
    for _position, label in sorted(found, key=lambda item: item[0]):
        if label not in ordered:
            ordered.append(label)
    return ", ".join(ordered)


def extract_context(message: str) -> dict[str, Any]:
    """Extract only explicitly stated details, never assumed ones."""
    lower = message.casefold()
    context: dict[str, Any] = {}

    service = _match_service(lower)
    if service:
        context["service"] = service

    dates: list[str] = []
    for weekday in WEEKDAYS:
        if re.search(rf"\b{weekday}\b", lower):
            dates.append(weekday.title())
    if re.search(r"\btoday\b", lower):
        dates.append("today")
    if re.search(r"\bday\s+after\s+tomorrow\b", lower):
        dates.append("day after tomorrow")
    elif re.search(r"\btomorrow\b", lower):
        dates.append("tomorrow")
    for month in MONTHS:
        if re.search(rf"\b{month}\b", lower):
            dates.append(month.title())
    numeric_date = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\b",
        lower,
    )
    if numeric_date:
        dates.append(f"{numeric_date.group(1)} {numeric_date.group(2).title()}")
    relative = re.search(
        r"\b(?:this|next|coming)\s+(?:week|weekend|month|saturday|sunday)\b", lower
    )
    if relative:
        dates.append(relative.group(0))
    if re.search(r"\btonight\b", lower):
        dates.append("today")
    if dates:
        seen: list[str] = []
        for item in dates:
            if item not in seen:
                seen.append(item)
        context["date"] = ", ".join(seen)

    clock = CLOCK_RE.search(message)
    if clock:
        if clock.group("hour"):
            value = f"{clock.group('hour')}"
            if clock.group("minute"):
                value += f":{clock.group('minute')}"
            value += clock.group("period").lower()
            context["time"] = value
        else:
            context["time"] = f"{clock.group('hour24')}:{clock.group('minute24')}"
    else:
        part = PART_OF_DAY_RE.search(lower)
        if part:
            context["time"] = part.group(0).lower()

    areas = [
        (lower.find(term), label)
        for term, label in AREAS
        if re.search(rf"\b{re.escape(term)}\b", lower)
    ]
    if areas:
        ordered_areas: list[str] = []
        # Prefer the longer specific label (Khar West over Khar) at the same spot.
        for _position, label in sorted(
            areas, key=lambda item: (item[0], -len(item[1]))
        ):
            if label not in ordered_areas:
                ordered_areas.append(label)
        # Drop a shorter area label contained inside a longer one.
        ordered_areas = [
            label
            for label in ordered_areas
            if not any(
                label != other and label.casefold() in other.casefold()
                for other in ordered_areas
            )
        ]
        context["location"] = ", ".join(ordered_areas)

    if re.search(r"\b(?:at\s+home|home\s+service|home\s+services|doorstep|door\s+step|home\s+visit)\b", lower):
        context["place"] = "home service"
    elif re.search(r"\b(?:parlour|parlor|salon|shop|in\s+store)\b", lower):
        context["place"] = "parlour"

    occasion = next((label for term, label in OCCASIONS if term in lower), None)
    if occasion:
        context["occasion"] = occasion

    budget = BUDGET_RE.search(message) or EXPLICIT_AMOUNT_RE.search(message)
    if budget:
        symbol = _currency_symbol(budget.group("symbol"))
        amount = budget.group("amount")
        suffix = (budget.group("suffix") or "").lower()
        # Keep the customer's figure exactly as stated; never assume a currency.
        context["budget"] = f"{symbol}{amount}{suffix}"
        context["budget_currency"] = symbol or "unclear"

    name = NAME_RE.search(message)
    if name:
        context["name"] = name.group("name").strip()

    return context


def merge_context(
    existing: dict[str, Any], incoming: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(existing or {})
    for key, value in incoming.items():
        if value:
            merged[key] = value
    return merged


def detect_intent(message: str) -> str:
    lower = message.casefold().strip()

    # Only a greeting on its own is a greeting. A greeting plus a real question
    # should reach the substantive intent instead.
    if GREETING_ONLY_RE.match(lower):
        return "greeting"
    if WEBSITE_RE.search(message):
        return "website"
    if HUMAN_ASSISTANCE_RE.search(message):
        return "human_assistance"
    if POLICY_RE.search(message):
        return "policy"
    if PAYMENT_RE.search(message):
        return "payment"
    if HOME_SERVICE_RE.search(message):
        return "home_service"
    if OFFERS_RE.search(message):
        return "offers"
    if HOURS_RE.search(message):
        return "hours"
    if CONTACT_RE.search(message):
        return "contact"
    if PRICING_RE.search(message):
        return "pricing"
    if APPOINTMENT_RE.search(message):
        return "appointment"
    if PACKAGE_RE.search(message):
        return "packages"
    if _match_service(lower) or _has_any(
        lower, ("service", "services", "do you do", "can you do", "offer")
    ):
        return "services"
    if LOCATION_RE.search(message):
        return "location"
    if _has_any(
        lower, ("who are you", "what are you", "about sparsh", "about the parlour")
    ):
        return "about"
    if _has_any(lower, ("thank", "thanks")):
        return "thanks"
    return "unknown"


def next_state(current: str, intent: str) -> str:
    if intent in {"appointment", "packages", "home_service", "offers", "pricing"}:
        return "collecting_details"
    if intent == "unknown":
        return current or "initial"
    return "enquiring"


class SparshBeautyConversationEngine:
    """Handles one message for one browser client in temporary memory only.

    No database, file write, transcript, or backup is used in this demo.
    """

    def __init__(
        self,
        store: InMemoryConversationStore | None = None,
        provider: AIProvider | None = None,
        profile: BusinessProfile | None = None,
    ) -> None:
        self.store = store or InMemoryConversationStore()
        if provider is None:
            self.provider = create_provider()
            self.provider_status = describe_provider()
        else:
            self.provider = provider
            self.provider_status = status_for_provider(provider)
        self.profile = profile or load_knowledge()

    def handle(self, client_id: str, message: str, reset: bool = False) -> dict[str, Any]:
        if not client_id or not client_id.strip():
            raise ValueError("client_id is required")
        text = (message or "").strip()
        if not text:
            raise ValueError("message is required")

        if reset:
            self.start_new(client_id)

        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        existing_context = conversation.get("context") or {}
        incoming_context = extract_context(text)
        merged_context = merge_context(existing_context, incoming_context)
        intent = detect_intent(text)

        # Short answers such as "tomorrow at 5" or "Silver Glow" continue the
        # booking conversation instead of starting a fresh generic question.
        if intent in {"services", "packages", "home_service"} and any(
            incoming_context.get(key)
            for key in ("date", "time", "name", "occasion")
        ):
            intent = "appointment"
        if intent == "unknown" and any(
            incoming_context.get(key)
            for key in (
                "service",
                "date",
                "time",
                "location",
                "place",
                "occasion",
                "name",
            )
        ):
            intent = "appointment"

        state = next_state(conversation.get("state", "initial"), intent)

        self.store.add_message(client_id, "user", text)
        self.store.save_conversation(client_id, state, merged_context)

        # The current user message is already stored. Pass the stored window as-is:
        # the provider maps it to chat roles without appending it again.
        conversation_history = self.store.get_messages(
            client_id, limit=MAX_CONVERSATION_MESSAGES
        )

        error: str | None = None
        try:
            response = self.provider.generate(
                message=text,
                intent=intent,
                context=merged_context,
                profile=self.profile,
                state=state,
                history=conversation_history,
            )
            active_status = self.provider_status
        except FalseHandoffError as exc:
            # The model proposed a handoff this prototype cannot perform.
            response = exc.safe_message
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except UnsafeResponseError:
            # Provide a context-aware safe fallback instead of the internal
            # guardrail message. Keep the guardrail status for diagnostics.
            response = self._safe_fallback_response(
                message=text,
                intent=intent,
                context=merged_context,
                state=state,
            )
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except ProviderError as exc:
            # Never fall back to mock output and claim real AI is working.
            error = exc.safe_message
            response = error
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_error",
                label="AI provider error",
                message=error,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )

        self.store.add_message(client_id, "assistant", response)

        result = {
            "client_id": client_id,
            "response": response,
            "state": state,
            "intent": intent,
            "context": merged_context,
            "provider_mode": self.provider.mode,
            "provider_status": active_status.status,
            "provider_label": active_status.label,
            "provider_message": active_status.message,
            "whatsapp_status": "disconnected",
        }
        if active_status.status == "groq_guardrail":
            result["guardrail"] = "unverified_claim"
        if error:
            result["error"] = error
        return result

    def _safe_fallback_response(
        self,
        message: str,
        intent: str,
        context: dict[str, Any],
        state: str,
    ) -> str:
        """Deterministic safe fallback when a Groq response fails validation."""
        _ = message, state
        budget = context.get("budget")
        budget_currency = context.get("budget_currency", "unclear")
        name = context.get("name")
        service = context.get("service")
        date = context.get("date")
        time = context.get("time")
        location = context.get("location")
        place = context.get("place")
        occasion = context.get("occasion")

        parts: list[str] = []
        if service:
            parts.append(f"{service}")
        if date:
            parts.append(f"{date}")
        if time:
            parts.append(f"{time}")
        if place:
            parts.append(f"{place}")
        if location:
            parts.append(f"in {location}")
        if occasion:
            parts.append(f"{occasion} occasion")

        if budget:
            if budget_currency == "unclear":
                base = "Thanks for sharing your budget. Which currency should I read that in?"
            else:
                base = f"Thanks! I've noted your budget of {budget}."
        elif parts:
            base = "Thanks for those details."
        else:
            base = "Thanks for your message."

        if name:
            base = f"Thanks, {name}. " + base.removeprefix("Thanks for those details. ").removeprefix("Thanks for your message. ")

        if parts:
            base += f" I've recorded: {', '.join(parts)}."

        base += (
            " I can use this to shape the enquiry, but I can't check availability, "
            "confirm an appointment, prices or payments here."
        )

        if not (budget and budget_currency == "unclear"):
            missing = []
            if not service:
                missing.append("service")
            if not date:
                missing.append("preferred date")
            if not time:
                missing.append("preferred time")
            if place == "home service" and not location:
                missing.append("your area for home service")
            if missing:
                ask = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
                base += f" If you'd like, share your {ask}."

        return base

    def start_new(self, client_id: str) -> dict[str, Any]:
        self.store.reset_conversation(client_id)
        self.store.create_conversation(client_id)
        greeting = self.provider.NEW_CONVERSATION_MESSAGE
        self.store.add_message(client_id, "assistant", greeting)
        return {
            "client_id": client_id,
            "status": "started",
            "state": "initial",
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }

    def get_history(self, client_id: str) -> dict[str, Any]:
        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        return {
            "client_id": client_id,
            "state": conversation.get("state", "initial"),
            "context": conversation.get("context") or {},
            "messages": self.store.get_messages(client_id),
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }

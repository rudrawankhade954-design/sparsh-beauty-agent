"""Keep customer-facing replies free of internal meta-disclaimers.

The assistant may say that the business confirms prices, availability or
bookings, but it must not append self-referential lines such as
"I can't check availability or confirm an appointment here." Those lines tell
the customer nothing useful and read as boilerplate. Business-specific honesty
(the handoff message, provider errors, listing caveats) is unaffected.
"""

from __future__ import annotations

import re

# Patterns that indicate the *AI* is disclaiming its own ability to
# check/confirm/quote/take payments etc. These are meta-disclaimers.
_I_CANT = (
    r"i\s+(?:can['\u2019]?t|cannot|can\s+not|couldn['\u2019]?t)"
    r"\s+(?:check|confirm|verify|take|quote|submit|cancel|reschedule|"
    r"apply\s+for|hold|make|guarantee|book)"
)

_I_AM_UNABLE = (
    r"i(?:['\u2019]m|\s+am|\s+was)\s+(?:not\s+able|unable)\s+to\s+"
    r"(?:check|confirm|verify|take|quote|submit|cancel|reschedule|book)"
)

# "I can use this to shape the enquiry"
_I_SHAPE = r"i\s+can\s+(?:use\s+(?:this|it|that)\s+to\s+shape|help\s+shape)"

# "This prototype/demo cannot..." — keep these because they document
# legitimate limitations of the demo system (not the AI's own ability).
# We DO NOT match them.

_META_DISCLAIMER_RE = re.compile(
    rf"(?:{_I_CANT}|{_I_AM_UNABLE}|{_I_SHAPE})",
    re.IGNORECASE,
)

# Split only where a sentence terminator is followed by whitespace, so domain
# names ("wa.me/91...", "inngoodhand.com") and decimals stay intact.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Clauses inside a sentence, so a mid-sentence disclaimer can be removed while
# the useful material on either side survives.
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;])\s+")

_LEADING_CONJUNCTION_RE = re.compile(r"^(?:and|but|so|then)\s+", re.IGNORECASE)

# A clause that follows a disclaimer is only worth keeping when it tells the
# customer what they can actually do next.
_ACTION_CUE_RE = re.compile(
    r"please|call|whatsapp|e-?mail|contact|reach|visit|book|share|tell|"
    r"let me know|check|you can|you may|you could|the team|our team|we can|"
    r"should be confirmed|\+\d",
    re.IGNORECASE,
)

# Last-resort line when a reply contained nothing except meta-disclaimers.
_FALLBACK_REPLY = "Could you share a little more detail about what you need?"


def _salvage(sentence: str) -> str:
    """Keep the useful clauses of a sentence that also contains a disclaimer."""
    clauses = [part.strip() for part in _CLAUSE_SPLIT_RE.split(sentence) if part.strip()]
    kept: list[str] = []
    after_disclaimer = False
    for index, clause in enumerate(clauses):
        if _META_DISCLAIMER_RE.search(clause):
            if index == 0 and not kept:
                after_disclaimer = True
            continue
        if after_disclaimer:
            if not _ACTION_CUE_RE.search(clause):
                # A bare list continuation ("...availability or bookings here")
                # rather than something the customer can act on.
                continue
            after_disclaimer = False
        clause = _LEADING_CONJUNCTION_RE.sub("", clause).strip().rstrip(",;").strip()
        if clause:
            kept.append(clause)
    if not kept:
        return ""
    text = ", ".join(kept)
    return text[0].upper() + text[1:]


def strip_meta_disclaimers(text: str) -> str:
    """Remove AI self-disclaimers from an outgoing reply; keep demo limitations."""
    if not text:
        return text
    sentences = [
        part.strip() for part in _SENTENCE_SPLIT_RE.split(text.strip()) if part.strip()
    ]
    if not any(_META_DISCLAIMER_RE.search(part) for part in sentences):
        return text
    kept: list[str] = []
    for sentence in sentences:
        if _META_DISCLAIMER_RE.search(sentence):
            salvaged = _salvage(sentence)
            if salvaged:
                kept.append(salvaged)
            continue
        kept.append(sentence)
    cleaned = " ".join(kept).strip()
    return cleaned or _FALLBACK_REPLY

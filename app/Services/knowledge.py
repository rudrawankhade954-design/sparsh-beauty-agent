"""Load read-only business research knowledge with provenance preserved.

These files contain business research only. No customer information is stored.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

from app.Core.config import settings
from app.Models.business import BusinessProfile, Fact, PackageListing, Promotion


@lru_cache(maxsize=1)
def load_knowledge() -> BusinessProfile:
    path = settings.knowledge_dir / "business.json"
    raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return BusinessProfile(
        name=raw["name"],
        website=raw["website"],
        website_status=raw["website_status"],
        facts=tuple(Fact(**item) for item in raw.get("facts", [])),
        packages=tuple(PackageListing(**item) for item in raw.get("packages", [])),
        promotions=tuple(Promotion(**item) for item in raw.get("promotions", [])),
        unknown_topics=tuple(raw.get("unknown_topics", [])),
    )


@lru_cache(maxsize=1)
def load_sources() -> list[dict[str, Any]]:
    path = settings.knowledge_dir / "sources.json"
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_evidence_ledger() -> list[dict[str, Any]]:
    path = settings.knowledge_dir / "evidence_ledger.json"
    return json.loads(path.read_text(encoding="utf-8"))


def fact_value(profile: BusinessProfile, key: str, fallback: str = "") -> str:
    fact = profile.fact(key)
    return fact.value if fact else fallback

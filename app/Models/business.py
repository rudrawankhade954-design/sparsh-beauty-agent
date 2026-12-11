"""Typed, provenance-labelled knowledge records for this agent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    confidence: str
    note: str = ""
    source_url: str | None = None
    source_date: str | None = None
    safe_to_state: bool = False
    caveat: str = ""

    @property
    def provenance(self) -> str:
        """Backward-compatible alias for the confidence label."""
        return self.confidence


@dataclass(frozen=True)
class PackageListing:
    label: str
    includes: str
    where: str
    price: str
    confidence: str
    note: str = ""
    source_url: str | None = None
    source_date: str | None = None
    safe_to_state: bool = False
    caveat: str = ""

    @property
    def provenance(self) -> str:
        return self.confidence


@dataclass(frozen=True)
class Promotion:
    label: str
    amount: str
    confidence: str
    note: str = ""
    source_url: str | None = None
    source_date: str | None = None
    safe_to_state: bool = False
    caveat: str = ""

    @property
    def provenance(self) -> str:
        """Backward-compatible alias for the confidence label."""
        return self.confidence


@dataclass(frozen=True)
class BusinessProfile:
    name: str
    website: str
    website_status: str
    facts: tuple[Fact, ...]
    packages: tuple[PackageListing, ...]
    promotions: tuple[Promotion, ...]
    unknown_topics: tuple[str, ...]

    def fact(self, key: str) -> Fact | None:
        for item in self.facts:
            if item.key == key:
                return item
        return None

    def promotion(self, keyword: str) -> Promotion | None:
        needle = keyword.casefold()
        for item in self.promotions:
            if needle in item.label.casefold():
                return item
        return None

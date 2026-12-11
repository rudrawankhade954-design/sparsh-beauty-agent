"""Server-side settings for Sparsh Beauty agent demo.

No customer data is written to disk. Conversation state is in memory only.
Provider credentials are read server-side and are never included in repr
output, logs, HTTP responses, or browser assets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

VALID_PROVIDER_MODES = frozenset({"mock", "groq", "auto"})
ALLOWED_ENV_KEYS = frozenset(
    {
        "PORT",
        "AI_PROVIDER_MODE",
        "TIMEZONE",
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GROQ_TIMEOUT_SECONDS",
        "GROQ_MAX_ATTEMPTS",
        "WHATSAPP_ENABLED",
        "CORS_ALLOWED_ORIGINS",
    }
)


def _load_local_env() -> None:
    """Load known server-side values from the gitignored project .env file.

    Real process environment variables always win. This keeps GROQ_API_KEY
    server-side and avoids a third-party dotenv dependency.
    """
    path = BASE_DIR / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in ALLOWED_ENV_KEYS:
            continue
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


_load_local_env()


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return min(max(value, minimum), maximum)


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return min(max(value, minimum), maximum)


def _env_bool(name: str) -> bool:
    return os.getenv(name, "").strip().casefold() in {"1", "true", "yes", "on"}


def _env_origins(name: str) -> tuple[str, ...]:
    """Parse exact browser origins (scheme://host[:port]) from a CSV env value."""
    raw = os.getenv(name, "")
    return tuple(
        part.rstrip("/")
        for part in (item.strip() for item in raw.split(","))
        if part
    )


@dataclass(frozen=True)
class Settings:
    app_name: str = "Sparsh Beauty WhatsApp Agent"
    business_name: str = "Sparsh Beauty"
    version: str = "1.0.0"
    port: int = field(default_factory=lambda: _env_int("PORT", 8020, 1, 65535))
    ai_provider_mode: str = field(
        default_factory=lambda: os.getenv("AI_PROVIDER_MODE", "mock").strip().lower()
    )
    timezone: str = field(default_factory=lambda: os.getenv("TIMEZONE", "Asia/Kolkata"))
    static_dir: Path = BASE_DIR / "static"
    knowledge_dir: Path = BASE_DIR / "data" / "knowledge"
    storage_mode: str = "in_memory"
    persistent_customer_storage: bool = False
    whatsapp_enabled: bool = False

    # Exact browser origins allowed for HTTP CORS and WebSocket handshakes.
    # Empty keeps the local same-origin demo behaviour.
    cors_allowed_origins: tuple[str, ...] = field(
        default_factory=lambda: _env_origins("CORS_ALLOWED_ORIGINS")
    )

    # Provider settings. The key is repr=False so accidental object logging
    # cannot expose it. Only the environment variable supplies the value.
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip(), repr=False
    )
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "").strip())
    groq_base_url: str = "https://api.groq.com/openai/v1"
    groq_timeout_seconds: float = field(
        default_factory=lambda: _env_float("GROQ_TIMEOUT_SECONDS", 15.0, 1.0, 60.0)
    )
    groq_max_attempts: int = field(
        default_factory=lambda: _env_int("GROQ_MAX_ATTEMPTS", 2, 1, 3)
    )

    @property
    def requested_provider_mode(self) -> str:
        mode = (self.ai_provider_mode or "").strip().lower()
        return mode if mode in VALID_PROVIDER_MODES else "mock"

    @property
    def groq_configured(self) -> bool:
        """True only when both server-side Groq values are non-empty."""
        return bool(self.groq_api_key.strip() and self.groq_model.strip())

    @property
    def effective_provider_mode(self) -> str:
        """Groq is used only when requested and fully configured."""
        if self.groq_configured and self.requested_provider_mode in {"groq", "auto"}:
            return "groq"
        return "mock"


settings = Settings()


"""Checks for the Render Blueprint and dependency split."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.Core.config import Settings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RENDER_FILE = PROJECT_ROOT / "render.yaml"
REQUIREMENTS = PROJECT_ROOT / "requirements.txt"
DEV_REQUIREMENTS = PROJECT_ROOT / "requirements-dev.txt"
CONFIG_JS = PROJECT_ROOT / "static" / "config.js"


def test_render_blueprint_uses_free_web_service_and_render_port() -> None:
    blueprint = yaml.safe_load(RENDER_FILE.read_text(encoding="utf-8"))
    services = blueprint.get("services")

    assert isinstance(services, list)
    assert len(services) == 1
    service = services[0]
    assert service["name"] == "sparsh-beauty-agent"
    assert service["type"] == "web"
    assert service["runtime"] == "python"
    assert service["plan"] == "free"
    assert service["healthCheckPath"] == "/health"
    assert service["autoDeploy"] is False
    assert (
        service["buildCommand"]
        == "python -m pip install --upgrade pip && python -m pip install -r requirements.txt"
    )
    assert (
        service["startCommand"]
        == "python -m uvicorn main:app --host 0.0.0.0 --port $PORT"
    )


def test_render_blueprint_has_no_secrets_or_persistent_storage() -> None:
    text = RENDER_FILE.read_text(encoding="utf-8")
    lowered = text.casefold()

    assert "gsk_" not in lowered
    assert "sk-" not in lowered
    assert "bearer " not in lowered
    assert "disk:" not in lowered
    assert "postgres" not in lowered
    assert "keyvalue" not in lowered
    assert "jas" not in lowered
    assert "hajj" not in lowered
    assert "umrah" not in lowered


def test_render_blueprint_declares_only_non_secret_defaults_and_prompts() -> None:
    blueprint = yaml.safe_load(RENDER_FILE.read_text(encoding="utf-8"))
    service = blueprint["services"][0]
    env = {item["key"]: item for item in service["envVars"]}

    assert env["AI_PROVIDER_MODE"]["value"] == "auto"
    assert env["TIMEZONE"]["value"] == "Asia/Kolkata"
    assert str(env["WHATSAPP_ENABLED"]["value"]).lower() == "false"

    for key in ("GROQ_API_KEY", "GROQ_MODEL", "CORS_ALLOWED_ORIGINS"):
        assert env[key].get("sync") is False
        assert "value" not in env[key]

    # Render supplies PORT automatically; the app must not override it.
    assert "PORT" not in env


def test_settings_read_render_assigned_port(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "10000")

    assert Settings().port == 10000


def test_default_local_port_is_distinct_from_other_agents() -> None:
    assert Settings().port == 8020


def test_requirements_separate_production_and_test_dependencies() -> None:
    production = REQUIREMENTS.read_text(encoding="utf-8").casefold()
    development = DEV_REQUIREMENTS.read_text(encoding="utf-8").casefold()

    assert "fastapi" in production
    assert "pydantic" in production
    assert "uvicorn[standard]" in production
    assert "pytest" not in production
    assert "httpx" not in production
    assert "pyyaml" not in production

    assert "-r requirements.txt" in development
    assert "pytest" in development
    assert "httpx" in development
    assert "pyyaml" in development


def test_python_version_is_pinned_to_313() -> None:
    version = (PROJECT_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert version == "3.13"


def test_frontend_config_keeps_empty_local_defaults_and_no_secrets() -> None:
    text = CONFIG_JS.read_text(encoding="utf-8")
    lowered = text.casefold()

    assert 'apiBaseUrl: ""' in text
    assert 'wsBaseUrl: ""' in text
    assert "onrender.com" in lowered
    assert "gsk_" not in lowered
    assert "groq_api_key" not in lowered
    assert "bearer " not in lowered


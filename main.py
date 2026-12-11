"""Sparsh Beauty WhatsApp-style agent application."""

from __future__ import annotations

from typing import Sequence

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.API.chat import router as chat_router
from app.API.whatsapp import router as whatsapp_router
from app.Core.config import settings
from app.Services.ai_provider import describe_provider

app = FastAPI(
    title=settings.app_name,
    version=settings.version,
    description=(
        "Demo beauty assistant for Sparsh Beauty with mock AI by "
        "default, optional server-side Groq AI, and WhatsApp disconnected."
    ),
)

app.include_router(chat_router)
app.include_router(whatsapp_router)


def configure_cors(application: FastAPI, origins: Sequence[str]) -> None:
    """Allow only exact configured origins. WebSocket checks use the same list."""
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )


configure_cors(app, settings.cors_allowed_origins)

app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    return FileResponse(settings.static_dir / "index.html")


@app.get("/chat/interface", include_in_schema=False)
def chat_interface() -> FileResponse:
    return FileResponse(settings.static_dir / "index.html")


@app.get("/health")
def health() -> dict[str, object]:
    provider = describe_provider()
    return {
        "status": "healthy",
        "framework": "FastAPI",
        "business": settings.business_name,
        "ai_provider_mode": provider.effective_mode,
        "ai_provider_requested_mode": provider.requested_mode,
        "provider_status": provider.status,
        "provider_label": provider.label,
        "provider_message": provider.message,
        "groq_configured": provider.configured,
        "whatsapp_status": "disconnected",
        "storage_mode": settings.storage_mode,
        "customer_data_written_to_disk": settings.persistent_customer_storage,
        "default_port": settings.port,
        "version": settings.version,
    }


"""Explicitly disconnected WhatsApp adapter.

This module exists to show where a real integration would go. It never stores
a number, never registers, never pairs, never requests an OTP and never sends.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter

router = APIRouter()


class WhatsAppGateway:
    enabled: bool = False

    def status(self) -> dict[str, Any]:
        return {
            "connected": False,
            "status": "disconnected",
            "enabled": self.enabled,
            "credentials_configured": False,
            "phone_number": None,
            "reason": "Demo build: no WhatsApp credentials, registration or sending.",
        }

    def send_text(self, client_id: str, text: str) -> None:
        raise RuntimeError("WhatsApp sending is disabled in this build.")


gateway = WhatsAppGateway()


@router.get("/whatsapp/status")
def whatsapp_status() -> dict[str, Any]:
    return gateway.status()


"""Test bootstrap: import the project and force offline mock mode."""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Automated tests must never call a real provider or read the developer .env.
os.environ.setdefault("AI_PROVIDER_MODE", "mock")
os.environ.setdefault("GROQ_API_KEY", "")
os.environ.setdefault("GROQ_MODEL", "")
os.environ.setdefault("CORS_ALLOWED_ORIGINS", "")

CLIENT_ROOT = Path(__file__).resolve().parents[1]
if str(CLIENT_ROOT) not in sys.path:
    sys.path.insert(0, str(CLIENT_ROOT))

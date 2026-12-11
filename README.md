# Sparsh Beauty AI Assistant

An isolated, WhatsApp-style conversational agent for **Sparsh Beauty**, a beauty
parlour at Shop 41, Janai Mauli Building, Chakki Galli, Ram Mandir Road, Danda,
Khar West, Mumbai, Maharashtra 400052, India.

This is a **prototype demonstration**. It is not connected to the parlour's live
WhatsApp, booking, payment or salon systems, and it cannot confirm prices,
appointment availability, bookings or payments.

## What it does

- Holds a natural, conversation-first chat with real conversation history.
- Answers general beauty and grooming questions separately from verified
  business facts.
- Keeps replies short (normally 2-5 sentences, one follow-up question).
- Uses an in-memory conversation store only: no customer data is written to disk.
- Runs in deterministic mock mode until **Sparsh Beauty-specific** Groq values are
  configured.
- Shows provenance for every business fact in `data/knowledge/`.

## Business facts

All business-specific claims come from `data/knowledge/business.json`, with
source URLs and access dates in `data/knowledge/sources.json` and
`data/knowledge/evidence_ledger.json`. The website was reviewed on 2026-12-11.

Key details:

- Address: Shop 41, Janai Mauli Building, Chakki Galli, Ram Mandir Road, Danda,
  Khar West, Mumbai 400052
- Phone / WhatsApp: +91 87798 63338
- Website: https://sparshbeauty.in
- WhatsApp: https://wa.me/918779863338
- Parlour hours: the site shows 10 AM to 9 PM and also Monday-Sunday 11:00-21:00
  (inconsistent, so confirm before visiting)
- Home-service hours: 10 AM to 5 PM, nearby Khar West, Santacruz West and
  Bandra West (subject to availability)
- Services: facials, cleanup, waxing, threading, manicure and pedicure, hair
  services and makeup
- Packages: Silver Glow, Gold Radiance and Platinum Luxury (website listings,
  prices subject to confirmation)

The assistant must not invent any individual service price, discount, offer or
availability, and must tell the customer that Sparsh Beauty confirms final
pricing and availability directly.

## Safety rules

- No invented prices, discounts, offers, appointment availability, inclusions,
  policies, contact details, booking statuses or callbacks.
- A customer's own budget, dates and area are treated as enquiry context, never
  as a business price or confirmation.
- If no currency is stated, the assistant asks which currency instead of
  assuming one.
- No medical, allergy or dermatology advice; medical concerns are referred to a
  qualified professional.
- No false handoff: the assistant cannot forward an enquiry to a person.
- Provider errors are reported honestly; mock text is never substituted for a
  failed live AI response.
- Hours are quoted with a caveat and never presented as live status.

## Project layout

```
sparsh-beauty-agent/
  main.py                       FastAPI app, health check, static hosting
  app/
    API/chat.py                 HTTP and WebSocket chat endpoints
    API/whatsapp.py             Disabled WhatsApp integration stub
    Core/config.py              Settings and environment handling
    Core/memory_store.py        Bounded in-memory conversation store
    Models/business.py          Provenance-labelled knowledge models
    Services/ai_provider.py     Mock and optional Groq providers, guardrails
    Services/conversation_engine.py  Intent, context and reply orchestration
    Services/knowledge.py       Knowledge loaders
  data/knowledge/               Business facts, sources and evidence ledger
  static/                       Chat interface
  Tests/                        Unit and integration tests
  render.yaml                   Render Blueprint (autoDeploy: false)
```

## Run locally

```powershell
cd sparsh-beauty-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8020
```

`.env` keeps `AI_PROVIDER_MODE=auto`, so the Groq key is used whenever it is
present. To force deterministic offline replies for a demo, set
`$env:AI_PROVIDER_MODE = "mock"` in that terminal before starting the app.

Open http://127.0.0.1:8020. Localhost is only for development; deployment targets
Render directly.

### Check whether the AI is actually connected

- The chat header shows **AI connected** when Groq is active, or
  **Mock demo mode - AI not connected** when it is not.
- `GET /health` reports `ai_provider_mode`, `provider_status` and
  `groq_configured`.
- If you see mock mode in a deployment, the server is missing `GROQ_API_KEY` or
  `GROQ_MODEL`. Add them in the Render dashboard and redeploy. The app never
  pretends mock replies are AI output.

## Run the tests

```powershell
python -m pytest -q
```

Tests never call a real AI provider and never spend API credits.

## Provider configuration

The default `AI_PROVIDER_MODE=auto` uses Groq only when **both** `GROQ_API_KEY`
and `GROQ_MODEL` are set; otherwise it stays in deterministic mock mode.

The demo Groq key is stored in the local gitignored `.env` (and in the Render
dashboard), never in the repository. For a real client, use a separate API key.
Tests always force mock mode, so they never spend API credits.

## Render deployment

See `DEPLOY_RENDER.md`. The blueprint sets `autoDeploy: false`, so no release
happens without an explicit human action.

## Limitations

- No live WhatsApp connection.
- No booking, payment or provider API access.
- No persistent customer storage.
- Website content can change at any time and is not a live quote.

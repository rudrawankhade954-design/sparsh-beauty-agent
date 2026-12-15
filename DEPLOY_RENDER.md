# Render deployment checklist - Sparsh Beauty agent

Status: **prepared, not deployed.** No Render service exists yet.

This project is deployed directly to Render. It is not hosted on localhost and
no background local server is required. Run tests in-process instead.

- Repository: `rudrawankhade954-design/sparsh-beauty-agent`
- Blueprint: `render.yaml`
- Service name: `sparsh-beauty-agent`
- Runtime: Python 3.13 (`.python-version`)
- Plan: free
- Region: Singapore
- Health check: `/health`
- Auto-deploy: **disabled** (`autoDeploy: false`)

## 1. Before you start

Confirm locally, without starting a server:

```powershell
cd sparsh-beauty-agent
python -m pytest -q
```

Expected: all tests pass. No `.env`, API key or customer data may be committed.

Check that the working tree is clean and pushed:

```powershell
git status --short
git log --oneline -3
```

## 2. Create the Blueprint

1. Sign in to <https://dashboard.render.com>.
2. Choose **New -> Blueprint**.
3. Connect GitHub and select this project's own repository.
4. Render reads `render.yaml` and shows one service, `sparsh-beauty-agent`.
5. Confirm the name, **Free** plan, **Singapore** region and `/health` path.

Do not click deploy until step 3 is complete and the release is explicitly
confirmed.

## 3. Enter environment variables

Render prompts for the values marked `sync: false`. Enter them in the dashboard
only - never in `render.yaml` or the repository.

| Key | Value |
| --- | --- |
| `GROQ_API_KEY` | The day's shared demo Groq key, entered in the Render dashboard only |
| `GROQ_MODEL` | `openai/gpt-oss-20b` (or another current model on that key) |
| `CORS_ALLOWED_ORIGINS` | Leave blank when the app serves its own frontend |

Already declared in the blueprint and requiring no input:

| Key | Value |
| --- | --- |
| `AI_PROVIDER_MODE` | `auto` |
| `TIMEZONE` | `Asia/Kolkata` |
| `WHATSAPP_ENABLED` | `false` |

`PORT` is supplied by Render automatically. Do not set it.

## 4. Deploy manually

1. Click **Apply** / **Create Service** only after explicit confirmation.
2. Watch the build log: dependencies install from `requirements.txt`.
3. Wait for the service to become **Live**.

Because `autoDeploy` is `false`, later pushes to `main` do not deploy by
themselves. Use **Manual Deploy -> Deploy latest commit** when you decide to
release.

## 5. Verify after deploy

Replace `<service>` with the public hostname Render assigns.

| Check | Expected |
| --- | --- |
| `GET https://<service>/health` | `status: healthy`, business name present, `ai_provider_mode: groq`, `groq_configured: true`, `whatsapp_status: disconnected`, `customer_data_written_to_disk: false` |
| `GET https://<service>/` | The chat interface loads and the header shows **AI connected** |
| Send "I'd like a facial on Saturday at home in Khar West" | Natural follow-up; no invented price or confirmed slot |
| Send "How much is the Gold Radiance package?" | Quotes the website listing as indicative and says Sparsh Beauty confirms the final price |
| Send "Book it and take payment" | Refuses; no booking/payment claim |
| Send "Can I speak to a human?" | Truthful "cannot transfer" message with `+91 87798 63338` |
| Send a follow-up in the same browser tab | Remembers the earlier service and details |

If `/health` reports `provider_status: groq_error`, the key or model is wrong;
fix it in the Render dashboard. If it reports `ai_provider_mode: mock` with
`groq_configured: false`, the environment variables were never saved - the
chat header will also show **Mock demo mode - AI not connected**. The app will
not silently fall back to mock once a key is present and valid.

## 6. Security rules

- The real `.env` stays local and gitignored; it is never deployed as a file.
- The demo Groq key exists only in the Render dashboard environment.
- Rotate the key immediately if it is ever pasted into a chat, committed, or
  exposed in a screenshot.
- Conversation state is in memory only and is lost on restart or redeploy.
- This demonstration has no WhatsApp connection, booking, payment or
  availability lookup, and no human handoff.

## 7. Rollback

1. Open the service -> **Deploys**.
2. Select the last known-good deploy.
3. Choose **Redeploy**.

No database or disk state needs restoring because none is used.

## Groq free-tier limits and reply behaviour

The demo uses the shared server-side Groq key. Groq's free plan changed on
14 December 2026 to **10 requests/minute, 100 requests/day, 8,000 tokens/minute
and 200,000 tokens/day per organisation**. Every demo agent that uses the same
key shares that single allowance.

How the agent behaves when a limit is reached:

- **Per-minute token limit (HTTP 429 with a short `retry-after`)**: the provider
  waits for the window to reset (up to 20 seconds per attempt, three attempts in
  total) and then answers normally. The reply is slower, not lost.
- **Daily request limit (reset hours away)**: the provider stops immediately and
  returns an honest message. The browser shows "The assistant has reached its AI
  usage limit for now." No mock answer is substituted.
- Prompt size and conversation memory are bounded so one reply uses roughly
  2,000-3,500 prompt tokens, and `reasoning_effort` is `low` so completion tokens
  stay small.
- `GROQ_MAX_ATTEMPTS` (1-4) controls how many total attempts a single reply may
  make. The default is 3.

A full demo day across all ten agents needs a Groq **Developer plan** key
(1,000 requests/minute and 500,000 requests/day) or a separate organisation key
per agent. One shared free key supports roughly 100 customer messages per day in
total.

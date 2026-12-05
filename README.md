# Remonode Assistant

A personal AI assistant that runs on **free-tier model APIs** — no GPU or local
LLM required. Optional speech models run locally.

Built with **Python 3.11+ · LangChain 1.x · LangGraph · SQLite · FastAPI ·
python-telegram-bot**. Reachable from your terminal, local voice, an HTTP API,
or Telegram.
It searches the web, remembers facts across restarts, keeps a sandboxed
workspace, sets reminders that actually fire, and can send reviewed email.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/langchain-1.x-1C3C3C)](https://docs.langchain.com/)
[![Tests](https://img.shields.io/badge/tests-26%20passing-brightgreen)](#testing)
[![License](https://img.shields.io/badge/license-add%20one-lightgrey)](#license)

> **New here?** Read **[GUIDE.md](GUIDE.md)** — the full tutorial covering free
> API keys, every file in the project, and a complete VPS deployment walkthrough.

---

## Features

- **Free to run** — Groq (1,000 req/day), Gemini free tier, or OpenRouter
  `:free` models. Optional automatic fallback between providers.
- **Real agent loop** — `create_agent` with tool calling, streaming, and
  conversation persistence via a SQLite checkpointer.
- **20 built-in tools** — web search, page fetching, long-term memory, file
  workspace, clock, reminders, and consent-aware email.
- **Safe by default** — SSRF guard on URL fetching, path-traversal guard on
  files, model/tool call limits, opt-in and confirmation gates for email, and
  prompt-injection instructions.
- **Three text interfaces, one agent** — CLI, FastAPI (with SSE streaming and bearer
  auth), Telegram bot with a user allowlist.
- **Optional voice** — local CLI speech recognition/synthesis and Telegram
  voice-note input with optional spoken replies; no voice API key.
- **Deploy-ready** — Dockerfile, docker-compose, hardened systemd units, Caddy
  HTTPS config, backup instructions.
- **Tested offline** — no API key or network required.

---

## Example session

*Illustrative and abridged — real output depends on the model and the web.*

```text
you > search the web for the latest Python release and summarise it

assistant > [calls web_search, then fetch_url on python.org]
  Current stable release, release date, and the headline changes:
  • new syntax and standard-library additions
  • performance and platform-support notes
  Sources: python.org/downloads, docs.python.org/whatsnew

you > remember that I live in Lagos and prefer short answers
assistant > Saved memory 'home_city' and 'answer_style'.

you > remind me in 2 minutes to stretch
assistant > Reminder #1 set for Friday 27 November 2026 at 09:41 WAT: stretch

you > write ideas.md with 5 weekend project ideas, then read it back
assistant > Wrote 412 characters to ideas.md.
  1. CLI habit tracker backed by SQLite
  2. Telegram bot that summarises RSS feeds
  ...
```

---

## Architecture

```
      Telegram            Terminal (CLI)           HTTP client
          │                     │                       │
          ▼                     ▼                       ▼
 python-telegram-bot       Rich console            FastAPI + SSE
          └──────────────┬──────┴───────────────────────┘
                         ▼
              thread_id + chat context
                         ▼
        ┌────────────────────────────────────┐
        │  LangGraph agent (create_agent)    │
        │                                    │
        │  system prompt + live clock        │
        │  model: Groq → Gemini → OpenRouter │
        │  12 tools                          │
        │  middleware: call limits, retries, │
        │  summarisation, provider fallback  │
        └───────────────┬────────────────────┘
                        │
        ┌───────────────┴────────────────┐
        ▼                                ▼
 data/checkpoints.db              data/assistant.db
 conversation state               memories + reminders
```

---

## Quick start

```bash
# 1. Activate the virtual environment
venv\Scripts\activate           # Windows
# source venv/bin/activate      # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# Optional: install local and Telegram voice-note support
pip install -r requirements-voice.txt

# 3. Create your config
copy .env.example .env          # Windows
# cp .env.example .env          # Linux / macOS

# 4. Add ONE free API key to .env (see below), then run
python -m assistant.interfaces.cli
```

Minimum `.env`:

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=gsk_...
TIMEZONE=Africa/Lagos
```

Verify the setup without spending quota:

```bash
python -m pytest        # 26 passed
```

---

## Free model providers

| Provider | Free allowance (Nov 2026) | Good models | Get a key |
|---|---|---|---|
| **Groq** — recommended start | 30 req/min · **1,000 req/day** · 8K tok/min · 200K tok/day · no card | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` | <https://console.groq.com/keys> |
| **Google Gemini** | free tier per model, Flash-Lite most generous; 1M context | `gemini-3.5-flash`, `gemini-3.1-flash-lite` | <https://aistudio.google.com/apikey> |
| **OpenRouter** | 20 req/min · 50 req/day on `:free` (1,000 after one-time $10) | any model ending in `:free` | <https://openrouter.ai/keys> |

Limits change — always check the provider's live rate-limit page (linked in
[GUIDE.md](GUIDE.md#2-free-model-apis-and-how-to-get-keys)).

Add a fallback chain so one provider outage does not stop you:

```dotenv
LLM_FALLBACKS=google_genai:gemini-3.5-flash,openrouter:vendor/model:free
```

---

## Configuration

All settings live in `.env`. The most useful ones:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `google_genai`, `openrouter`, `openai` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | model name for that provider |
| `LLM_FALLBACKS` | empty | comma-separated `provider:model` chain |
| `TEMPERATURE` | `0.3` | 0 = deterministic, 1 = creative |
| `MAX_OUTPUT_TOKENS` | `2048` | cap per response |
| `TIMEZONE` | `Africa/Lagos` | IANA zone for clock and reminders |
| `DATA_DIR` | `data` | SQLite, workspace, indexes |
| `MAX_MODEL_CALLS_PER_RUN` | `12` | loop guard |
| `MAX_TOOL_CALLS_PER_RUN` | `10` | tool-spam guard |
| `API_TOKEN` | empty | bearer token; empty disables auth |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | bind address |
| `ACCEEDING_TITANS_MCP_URL` | empty | optional authenticated MCP endpoint, ending in `/mcp/acceding-titans` |
| `ACCEEDING_TITANS_MCP_TOKEN` | empty | Sanctum personal access token for the member account the agent should use |
| `TELEGRAM_BOT_TOKEN` | empty | from @BotFather |
| `TELEGRAM_ALLOWED_USER_IDS` | empty | comma-separated allowlist |
| `TELEGRAM_VOICE_REPLIES_ENABLED` | `true` | boolean; send a spoken voice note after a voice-note request; text replies remain enabled |
| `BROWSER_ENABLED` | `false` | opt in to visible, allowlisted browser control |
| `BROWSER_ALLOWED_DOMAINS` | `localhost,127.0.0.1,::1` | comma-separated exact hostnames; owner can dynamically add/remove hosts |
| `MAIL_SMTP_HOST` / `MAIL_SMTP_PORT` | empty / `587` | TLS-enabled outgoing mail server |
| `MAIL_SMTP_USERNAME` / `MAIL_SMTP_PASSWORD` | empty | SMTP login, if required by the provider |
| `MAIL_SMTP_USE_SSL` | `false` | set `true` for implicit TLS, commonly port 465 |
| `MAIL_FROM_ADDRESS` / `MAIL_FROM_NAME` | empty / `Remonode Assistant` | sender identity |
| `VOICE_ENABLED` | `false` | opt in to the local voice interface |
| `VOICE_STT_ENGINE` / `VOICE_STT_MODEL` | `faster-whisper` / `base` | offline transcription backend/model |
| `VOICE_TTS_ENGINE` / `VOICE_TTS_VOICE` | `piper` / `en_US-hifi_tts_92-medium` | offline speech backend/voice |
| `VOICE_VAD_ENGINE` | `webrtcvad` | local speech start/end detection |
| `VOICE_LANGUAGE` | `en` | STT language code; `auto` enables detection |
| `VOICE_SAMPLE_RATE` | `16000` | microphone sample rate in Hz |
| `VOICE_VAD_SENSITIVITY` | `2` | VAD aggressiveness, 0–3 |
| `VOICE_INPUT_MODE` | `push_to_talk` | `push_to_talk` or `continuous` |
| `VOICE_PTT_KEY` | `space` | hold key used in push-to-talk mode |
| `VOICE_INTERRUPTIBLE` | `true` | allow speech to interrupt a reply |
| `VOICE_DEVICE_INDEX` / `VOICE_OUTPUT_DEVICE_INDEX` | system default | optional input/output device indexes |
| `VOICE_END_SILENCE_MS` | `700` | silence duration that ends an utterance |
| `VOICE_MAX_UTTERANCE_SECONDS` | `30` | maximum recording length per turn |
| `VOICE_MODEL_DIR` | `DATA_DIR/voice/models` | local cache for voice model files |

Full reference: [GUIDE.md → Appendix A](GUIDE.md#appendix-a--env-reference).

### Acceding Titans MCP

The agent can discover and call the authenticated Acceding Titans MCP tools
from its CLI, HTTP API, Telegram, and voice interfaces. Add the Laravel MCP
endpoint and a dedicated Sanctum personal access token to the agent's `.env`:

```dotenv
ACCEEDING_TITANS_MCP_URL=http://127.0.0.1:8001/mcp/acceding-titans
ACCEEDING_TITANS_MCP_TOKEN=<sanctum-personal-access-token>
```

Create the token for the member account the agent is authorized to act as, and
store it only in the agent's local `.env` or deployment secret manager. Do not
paste it into chat or commit it. The agent uses that one account's permissions
and entitlements; it does not impersonate other members. The URL above assumes
Laravel is running locally on `127.0.0.1:8001`; use HTTPS for a remote server.
The agent discovers tools during startup, so start Laravel first and restart
the agent after editing `.env`. If the MCP server is
unreachable or rejects the token, the assistant logs a warning and keeps
running without those tools; the HTTP `/health` response reports `mcp_tools`
and `mcp_error`. Leave both settings empty to run without the integration.
Both the documented `ACCEEDING_TITANS_MCP_*` spelling and the correctly
spelled `ACCEDING_TITANS_MCP_*` are accepted.

The initial MCP tools are read-only: account overview, opportunity search,
own support tickets, own freelance orders, and network impact. Changes,
payments, direct-message contents, staff notes, and birthday-surprise planning
are not exposed through these tools.

---

## Usage

### CLI

```bash
python -m assistant.interfaces.cli
```

Commands: `/new` (fresh conversation), `/memories` (show saved notes),
`/help`, `/exit`. Tokens stream as the agent works.

### Local voice

Voice is a separate, optional local interface. Install its extra dependencies,
set `VOICE_ENABLED=true` in `.env`, then run:

```bash
python -m assistant.interfaces.voice --list-devices
python -m assistant.interfaces.voice
```

Default mode is push-to-talk: hold Space while speaking. Set
`VOICE_INPUT_MODE=continuous` for VAD-controlled listening. The voice models
run locally after their first download; the recognized text is sent to the
agent’s existing configured LLM provider. CLI text and voice modes share the
same saved conversation thread; `/new` in the text CLI starts a new thread for
both modes.

The Telegram bot also accepts voice notes. Install `requirements-voice.txt` to
enable local Whisper transcription and Piper voice replies; no voice API key is
needed. Telegram always sends the normal text response, and
`TELEGRAM_VOICE_REPLIES_ENABLED=false` disables only the additional spoken
reply, not incoming voice-note support. `VOICE_ENABLED` controls only the local
microphone interface. See [GUIDE.md → §9.3](GUIDE.md#93-telegram) and
[§9.4](GUIDE.md#94-local-voice) for setup and troubleshooting.

### Browser control

Browser control is disabled by default. Install the optional dependency and
Chromium, then enable it in `.env`:

```powershell
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
```

```dotenv
BROWSER_ENABLED=true
BROWSER_ALLOWED_DOMAINS=localhost,127.0.0.1,::1
```

Ask the agent to list the browser allowlist, then open an approved HTTPS site.
The owner can dynamically allow an exact hostname by sending `BROWSER ALLOW
example.com` and remove it with `BROWSER REMOVE example.com`. Browser control
runs in a visible window on the machine running the agent; passwords, MFA, and
payment details must be entered directly by the owner there. The agent can
inspect pages, fill ordinary text fields, and choose labelled select options.
Button, checkbox, and high-impact link actions require an independent
confirmation after you review the page. Wildcards, arbitrary
scripts, downloads, and automated CAPTCHA/MFA bypass are not supported. See
[GUIDE.md → §9.6](GUIDE.md#96-browser-control) for safeguards and usage.

### HTTP API

```bash
python -m assistant.interfaces.api
```

Docs: <http://127.0.0.1:8000/docs>

```bash
curl -s http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message":"summarise the top HN story","thread_id":"demo","chat_id":"me"}'
```

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | liveness + configured model |
| `/chat` | POST | one message, returns the full reply |
| `/chat/stream` | POST | Server-Sent Events token stream |
| `/notifications` | GET | pull due reminders for a `chat_id` |

### Telegram

```dotenv
TELEGRAM_BOT_TOKEN=123456789:AAH...
TELEGRAM_ALLOWED_USER_IDS=123456789
```

```bash
python -m assistant.interfaces.telegram_bot
```

Create the bot with **@BotFather**, get your numeric id from **@userinfobot** (or
send `/id` to your bot). One process per token — two pollers cause a `Conflict`
error.

### Email

Configure the `MAIL_*` SMTP values in `.env`; the mail tool requires TLS and a
valid sender address. For SMTP submission on port 587, leave
`MAIL_SMTP_USE_SSL=false`; for implicit TLS on port 465, set it to `true`.
Provider credentials may be required. Do not put an account's regular password
in `.env`; use the provider's recommended app password or SMTP credential.

In chat, add a contact only after they explicitly opted in, then prepare an
individual or bulk email. The agent shows a preview and asks you to send a
short-lived confirmation code in a separate message before delivery. Bulk
messages use only opted-in contacts, are limited to 25 recipients per send, and
include an opt-out instruction. You can list, unsubscribe, or permanently erase
contacts through the agent. Drafts are plain text and scoped to the conversation
that created them.
See [GUIDE.md → Email](GUIDE.md#95-email) for setup examples.

---

## Project structure

```
assistant/
├── config.py            env-driven settings (pydantic-settings)
├── models.py            provider construction + fallback chain
├── graph.py             create_agent + middleware
├── prompts.py           system prompt
├── db.py                SQLite: memories, reminders, email consent and drafts
├── context.py           per-chat context passed to tools
├── messages.py          safe text extraction from message content
├── conversation.py      shared streamed conversation manager
├── rendering.py         independent live Markdown terminal renderer
├── reminders.py         background delivery loop
├── voice/
│   ├── audio.py         optional microphone and speaker I/O
│   ├── stt.py           local faster-whisper transcription
│   ├── tts.py           local Piper synthesis
│   ├── normalizer.py    Markdown-aware speech text normalization
│   ├── output.py        streaming speech and OGG/Opus encoding
│   ├── vad.py           WebRTC speech segmentation
│   └── session.py       voice turn and interruption handling
├── tools/
│   ├── web.py           web_search, fetch_url (SSRF guard)
│   ├── notes.py         remember, recall, forget
│   ├── files.py         read/write/list (workspace sandbox)
│   ├── time_tools.py    current_time
│   ├── reminders.py     create/list/cancel reminder
│   ├── email.py          consent-aware SMTP email tools
│   └── browser.py        optional allowlisted Playwright control
└── interfaces/
    ├── cli.py           Rich terminal chat
    ├── api.py           FastAPI + SSE + bearer auth
    ├── telegram_bot.py  Telegram bot + reminder delivery
    └── voice.py         optional local voice CLI
requirements-voice.txt   optional voice-only dependencies
requirements-browser.txt optional browser automation dependency
deploy/                  systemd units + Caddyfile
tests/                   offline test suite
Dockerfile               production image
docker-compose.yml       API + Telegram bot
```

---

## How it works

1. **Agent loop.** `create_agent` calls the model with the system prompt, history
   and tool schemas. If the model requests a tool, Python runs it and the result
   goes back into the loop. When no tool is requested, the answer is returned.
2. **Short-term memory.** Every conversation is checkpointed to
   `data/checkpoints.db` under a `thread_id`. Same id = same history; `/new` =
   clean slate.
3. **Long-term memory.** The `remember` tool writes key/value facts to
   `data/assistant.db`; `recall` searches them. These survive restarts.
4. **Guardrails.** Middleware caps model calls and tool calls per run, retries
   transient tool failures, summarises long conversations, and falls back to the
   next provider when one is rate-limited.
5. **Context.** Tools that have side effects (reminders) receive the current
   `chat_id` through `ToolRuntime`, so concurrent users never collide.

Deep dive: [GUIDE.md → chapter 5](GUIDE.md#5-the-langchain-concepts-you-just-used).

---

## Testing

```bash
python -m pytest
```

The suite uses a fake chat model, so it needs **no API key and no network**. It
covers the graph, a real tool-call round trip through `ToolRuntime`, the async
SQLite checkpointer, memory, reminders, time parsing, the filesystem sandbox,
and the HTTP API with and without auth. Voice/Telegram tests use fake agents
and speech models (plus an optional in-memory OGG/Opus round-trip); they need
no microphone or downloaded models.

---

## Deployment

**Docker**

```bash
cp .env.example .env && nano .env
docker compose up -d --build
docker compose logs -f api
```

**systemd (no Docker)**

```bash
sudo cp deploy/assistant-api.service /etc/systemd/system/
sudo cp deploy/assistant-telegram.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now assistant-api assistant-telegram
sudo journalctl -u assistant-api -f
```

**HTTPS** — point a DNS `A` record at the server, copy `deploy/Caddyfile` to
`/etc/caddy/Caddyfile`, replace the domain, and `sudo systemctl reload caddy`.
Caddy handles certificates automatically.

The full walkthrough — server sizing, SSH hardening, firewall, fail2ban,
backups, monitoring, updates — is in
[GUIDE.md → chapter 10](GUIDE.md#10-deploy-to-a-vps).

---

## Security

- API binds to `127.0.0.1` by default; put Caddy or nginx in front for TLS.
- Set `API_TOKEN` and `TELEGRAM_ALLOWED_USER_IDS` on any public deployment.
- `fetch_url` refuses private, loopback and link-local addresses (SSRF).
- File tools cannot escape `data/workspace` (path traversal).
- The system prompt treats tool output as untrusted data, not instructions.
- There is intentionally **no shell tool**. Never add one to an internet-facing
  agent without a disposable sandbox.
- Keep `.env` at `chmod 600` and never commit it.

More: [GUIDE.md → chapter 12](GUIDE.md#12-security).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No API key configured for provider` | set the key in `.env`, restart |
| `401 Invalid API key` | re-copy the key; check `LLM_PROVIDER` matches |
| `429 Too Many Requests` | wait, or configure `LLM_FALLBACKS` |
| `413 Request too large` in Telegram | history exceeds the model's token/minute budget; the bot logs it, resets that chat and retries once. Use a larger-budget primary model and set `LLM_FALLBACKS` |
| Agent answers but never uses tools | model lacks tool calling - use `gpt-oss-120b` or `gemini-3.5-flash` |
| `database is locked` | run one API replica; SQLite is single-writer |
| Reminder never fires | the API/Telegram/CLI process must stay running |
| Voice says it is disabled | set `VOICE_ENABLED=true` in `.env` |
| Voice cannot find a microphone/speaker | run `python -m assistant.interfaces.voice --list-devices`; check OS permissions and device indexes |
| Voice dependency/model download fails | install `requirements-voice.txt`; retry with internet access or verify the model/voice ID |
| Telegram voice note cannot be transcribed | install `requirements-voice.txt`; use a Telegram voice note and check the local Whisper model download |
| Telegram sends text but no voice note | set `TELEGRAM_VOICE_REPLIES_ENABLED=true`; check Piper model download and the bot log |
| Continuous mode interrupts itself | use headphones or switch to push-to-talk to reduce speaker echo |
| `Conflict: terminated by other getUpdates` | two bot processes share the token |
| `python3` opens Microsoft Store (Windows) | use `python` or `py` |

Full table: [GUIDE.md → chapter 13](GUIDE.md#13-troubleshooting).

---

## Roadmap

- [ ] Calendar tool + 07:00 daily briefing
- [ ] Read-only email triage
- [ ] RAG over personal documents
- [ ] Subagents (researcher + writer)
- [ ] Human-in-the-loop approval for write tools

---

## Documentation

| Document | Contents |
|---|---|
| **[GUIDE.md](GUIDE.md)** | complete tutorial: concepts, free keys, code tour, VPS deploy |
| **[README.md](README.md)** | this file — overview and quick start |
| `deploy/` | systemd units and Caddyfile, referenced by the guide |

---

## License

No license file is included yet. Add one before publishing — MIT is a common
choice for a personal project like this:

```text
MIT License · Copyright (c) 2026 <your name>
```

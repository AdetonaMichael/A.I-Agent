# Remonode Assistant

A personal AI assistant that runs on **free-tier model APIs** — no GPU, no local
model, no monthly bill.

Built with **Python 3.11+ · LangChain 1.x · LangGraph · SQLite · FastAPI ·
python-telegram-bot**. Reachable from your terminal, an HTTP API, or Telegram.
It searches the web, remembers facts across restarts, keeps a sandboxed
workspace, and sets reminders that actually fire.

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/langchain-1.x-1C3C3C)](https://docs.langchain.com/)
[![Tests](https://img.shields.io/badge/tests-11%20passing-brightgreen)](#testing)
[![License](https://img.shields.io/badge/license-add%20one-lightgrey)](#license)

> **New here?** Read **[GUIDE.md](GUIDE.md)** — the full tutorial covering free
> API keys, every file in the project, and a complete VPS deployment walkthrough.

---

## Features

- **Free to run** — Groq (1,000 req/day), Gemini free tier, or OpenRouter
  `:free` models. Optional automatic fallback between providers.
- **Real agent loop** — `create_agent` with tool calling, streaming, and
  conversation persistence via a SQLite checkpointer.
- **12 built-in tools** — web search, page fetching, long-term memory, file
  workspace, clock, and reminders.
- **Safe by default** — SSRF guard on URL fetching, path-traversal guard on
  files, model/tool call limits, prompt-injection instructions.
- **Three interfaces, one agent** — CLI, FastAPI (with SSE streaming and bearer
  auth), Telegram bot with a user allowlist.
- **Deploy-ready** — Dockerfile, docker-compose, hardened systemd units, Caddy
  HTTPS config, backup instructions.
- **Tested offline** — 11 tests, no API key or network required.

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
python -m pytest        # 11 passed
```

---

## Free model providers

| Provider | Free allowance (Nov 2026) | Good models | Get a key |
|---|---|---|---|
| **Groq** — recommended start | 30 req/min · **1,000 req/day** · 8K tok/min · 200K tok/day · no card | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` | <https://console.groq.com/keys> |
| **Google Gemini** | free tier per model, Flash-Lite most generous; 1M context | `gemini-2.5-flash`, `gemini-2.5-flash-lite` | <https://aistudio.google.com/apikey> |
| **OpenRouter** | 20 req/min · 50 req/day on `:free` (1,000 after one-time $10) | any model ending in `:free` | <https://openrouter.ai/keys> |

Limits change — always check the provider's live rate-limit page (linked in
[GUIDE.md](GUIDE.md#2-free-model-apis-and-how-to-get-keys)).

Add a fallback chain so one provider outage does not stop you:

```dotenv
LLM_FALLBACKS=google_genai:gemini-2.5-flash,openrouter:vendor/model:free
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
| `TELEGRAM_BOT_TOKEN` | empty | from @BotFather |
| `TELEGRAM_ALLOWED_USER_IDS` | empty | comma-separated allowlist |

Full reference: [GUIDE.md → Appendix A](GUIDE.md#appendix-a--env-reference).

---

## Usage

### CLI

```bash
python -m assistant.interfaces.cli
```

Commands: `/new` (fresh conversation), `/memories` (show saved notes),
`/help`, `/exit`. Tokens stream as the agent works.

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

---

## Project structure

```
assistant/
├── config.py            env-driven settings (pydantic-settings)
├── models.py            provider construction + fallback chain
├── graph.py             create_agent + middleware
├── prompts.py           system prompt
├── db.py                SQLite: memories, reminders
├── context.py           per-chat context passed to tools
├── messages.py          safe text extraction from message content
├── reminders.py         background delivery loop
├── tools/
│   ├── web.py           web_search, fetch_url (SSRF guard)
│   ├── notes.py         remember, recall, forget
│   ├── files.py         read/write/list (workspace sandbox)
│   ├── time_tools.py    current_time
│   └── reminders.py     create/list/cancel reminder
└── interfaces/
    ├── cli.py           Rich terminal chat
    ├── api.py           FastAPI + SSE + bearer auth
    └── telegram_bot.py  Telegram bot + reminder delivery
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
and the HTTP API with and without auth.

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
| Agent answers but never uses tools | model lacks tool calling — use `gpt-oss-120b` or `gemini-2.5-flash` |
| `database is locked` | run one API replica; SQLite is single-writer |
| Reminder never fires | the API/Telegram/CLI process must stay running |
| `Conflict: terminated by other getUpdates` | two bot processes share the token |
| `python3` opens Microsoft Store (Windows) | use `python` or `py` |

Full table: [GUIDE.md → chapter 13](GUIDE.md#13-troubleshooting).

---

## Roadmap

- [ ] Calendar tool + 07:00 daily briefing
- [ ] Read-only email triage
- [ ] Telegram voice notes via Whisper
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

# Remonode Assistant

A personal AI assistant built with **Python + LangChain 1.x + LangGraph**, running
entirely on **free-tier model APIs**. It can search the web, remember things
across restarts, use a scratch workspace, and set reminders — through a CLI, an
HTTP API, or a Telegram bot.

> Full tutorial, free-key guide and VPS deployment walkthrough: **[GUIDE.md](GUIDE.md)**

## Quick start

```bash
# 1. Activate the venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux/macOS

# 2. Install
pip install -r requirements.txt

# 3. Configure - add ONE free key
copy .env.example .env         # Windows
# cp .env.example .env         # Linux/macOS

# 4. Talk to it
python -m assistant.interfaces.cli
```

Get a free key from:

| Provider | Free tier | Get a key |
|---|---|---|
| **Groq** (recommended start) | ~30 req/min, 1,000 req/day, no card | https://console.groq.com/keys |
| **Google Gemini** | free tier, huge context | https://aistudio.google.com/apikey |
| **OpenRouter** | `:free` models, ~50 req/day | https://openrouter.ai/keys |

## Interfaces

```bash
python -m assistant.interfaces.cli            # terminal chat
python -m assistant.interfaces.api            # http://127.0.0.1:8000/docs
python -m assistant.interfaces.telegram_bot   # Telegram (needs TELEGRAM_BOT_TOKEN)
```

## Tests (no API key needed)

```bash
python -m pytest
```

## Layout

```
assistant/
  config.py            env-driven settings
  models.py            provider construction + free-tier fallback chain
  graph.py             create_agent + middleware (limits, retries, summarisation)
  db.py                SQLite: long-term memory + reminders
  prompts.py           system prompt
  tools/               web, notes, files, time, reminders
  interfaces/          cli.py, api.py, telegram_bot.py
deploy/                systemd units + Caddyfile
Dockerfile             production image
docker-compose.yml     API + Telegram bot
```

## Deploy

```bash
# Docker
cp .env.example .env && nano .env
docker compose up -d --build

# systemd (no Docker)
sudo cp deploy/assistant-api.service /etc/systemd/system/
sudo systemctl enable --now assistant-api
```

See [GUIDE.md](GUIDE.md) for the complete VPS walkthrough (hardening, HTTPS,
backups, monitoring).

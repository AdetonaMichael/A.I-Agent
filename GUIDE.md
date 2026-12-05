# Build a Personal AI Assistant on Free Models

**Python · LangChain 1.x · LangGraph · SQLite · FastAPI · local voice · Telegram · Ubuntu VPS**

This is the complete guide that goes with the code in this folder. It assumes you
can write basic Python but have never built an agent. By the end you will have a
personal assistant that:

- talks to you from a terminal, a local voice interface, an HTTP API, or Telegram,
- searches the web and reads pages,
- remembers facts across restarts,
- writes files in its own sandbox,
- sets reminders that actually fire,
- prepares individual and small opt-in bulk emails, with explicit confirmation
  before sending,
- runs 24/7 on a $4/month VPS (or a free-tier cloud VM),
- costs **$0** in model usage on free API tiers.

Everything described here is already implemented and tested in this repository.
The tests run offline, without an API key:

```bash
python -m pytest      # 26 passed
```

> **Versions used and verified:** Python 3.14.7, `langchain 1.5.2`,
> `langchain-core 1.8.5`, `langgraph 1.2.24`, `langgraph-checkpoint-sqlite 3.1.3`,
> `fastapi 0.165.0`, `python-telegram-bot 22.8`.
> Python 3.11+ works on a VPS.

---

## Table of contents

1. [The mental model](#1-the-mental-model)
2. [Free model APIs (and how to get keys)](#2-free-model-apis-and-how-to-get-keys)
3. [Local setup](#3-local-setup)
4. [Project tour, file by file](#4-project-tour-file-by-file)
5. [The LangChain concepts you just used](#5-the-langchain-concepts-you-just-used)
6. [Add your own tool](#6-add-your-own-tool)
7. [Memory: short-term vs long-term](#7-memory-short-term-vs-long-term)
8. [RAG over your own documents (optional)](#8-rag-over-your-own-documents-optional)
9. [Interfaces: CLI, HTTP API, Telegram, local voice, email, and browser](#9-interfaces-cli-http-api-telegram-local-voice-email-and-browser)
   - [Local voice interface](#94-local-voice)
   - [Outgoing email](#95-email)
   - [Browser control](#96-browser-control)
10. [Deploy to a VPS](#10-deploy-to-a-vps)
11. [Operating on free tiers](#11-operating-on-free-tiers)
12. [Security](#12-security)
13. [Troubleshooting](#13-troubleshooting)
14. [Roadmap: what to build next](#14-roadmap-what-to-build-next)

---

## 0. What you are building

```
        Telegram              Terminal (CLI)            HTTP client
            │                       │                       │
            ▼                       ▼                       ▼
   python-telegram-bot        Rich console             FastAPI + SSE
            └───────────────┬───────┴───────────────────────┘
                            ▼
                 thread_id + chat context
                            ▼
              ┌─────────────────────────────┐
              │   LangGraph agent           │
              │   create_agent(...)         │
              │                             │
              │  system prompt + live clock │
              │  model (Groq → Gemini → …)  │
              │  12 tools                   │
              │  middleware: limits, retry, │
              │  summarisation, fallback    │
              └──────────┬──────────────────┘
                         │
        ┌────────────────┴─────────────────┐
        ▼                                  ▼
  data/checkpoints.db               data/assistant.db
  conversation state                memories + reminders
```

| Layer | Choice | Why |
|---|---|---|
| Agent runtime | LangChain `create_agent` (LangGraph underneath) | the current, supported 1.x API |
| Model | Groq / Gemini / OpenRouter free tiers | $0, no local GPU |
| Conversation state | SQLite checkpointer | survives restarts, zero setup |
| Long-term memory | SQLite key/value | simple, inspectable, portable |
| Tools | plain Python functions + `@tool` | no framework lock-in |
| Interfaces | CLI, FastAPI, Telegram | one agent, many front doors |
| Deploy | systemd or Docker + Caddy | cheap, boring, reliable |

**What "advanced" means here.** Not a bigger model. An agent is advanced when it
has (a) useful tools, (b) memory, (c) guardrails so it cannot loop or burn your
quota, (d) fallbacks when a provider fails, and (e) a way for you to actually
reach it. All five are in this project.

---

## 1. The mental model

An agent is a **model calling tools in a loop until a task is done**.

```
user message
   │
   ▼
┌──────────────────────────────────────────────┐
│ 1. model reads: system prompt + history +    │
│    tool descriptions                         │
│ 2. model decides: answer, or call a tool     │
│ 3. if tool call → run Python function        │
│ 4. append result to history, go to 1         │
│ 5. no tool call → final answer               │
└──────────────────────────────────────────────┘
```

Everything else is *harness*: the prompt, the tools, the middleware, the
checkpointer. LangChain's `create_agent` builds that loop for you:

```python
from langchain.agents import create_agent

agent = create_agent(
    model="groq:openai/gpt-oss-120b",
    tools=[web_search, remember, ...],
    system_prompt="You are my assistant...",
)
result = agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
```

Three consequences that shape the whole design:

1. **One user turn can be many model calls.** "Search X, read the top result,
   compare with Y, save a note" = 1 + 1 + 1 + 1 + 1 requests. On a 1,000
   requests/day free tier that is ~200 real conversations. Plan for it.
2. **The model only knows what is in the context window.** Tool output, history
   and the system prompt compete for space. That is why this project truncates
   fetched pages and summarises long conversations.
3. **Tools are the product.** A mediocre model with a good `web_search` +
   `fetch_url` beats a great model with no tools. Spend your time on tools.

---

## 2. Free model APIs (and how to get keys)

### 2.1 The shortlist

Free tiers change often. These were checked in **November 2026**; the links are
the source of truth.

| Provider | Free limits (approx.) | Good models | Card needed? | Best for |
|---|---|---|---|---|
| **Groq** | 30 req/min · **1,000 req/day** · 8K tokens/min · 200K tokens/day | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` | No | Fast agent loops, tool calling |
| **Google Gemini** | free tier per model; roughly 5–15 req/min and 250–1,500 req/day (Flash-Lite is the most generous) | `gemini-3.5-flash`, `gemini-3.1-flash-lite` | No | Long documents, 1M-token context |
| **OpenRouter** | 20 req/min · **50 req/day** on `:free` models (1,000/day after a one-time $10 top-up) | any model tagged `:free` | No | Variety, backup provider |
| Cerebras | free tier, very fast inference | Llama / Qwen family | No | Speed experiments |
| GitHub Models | free with a GitHub account, low rate limits | GPT-class, Llama, Mistral | No | Prototyping |
| Mistral | free "experiment" tier | `mistral-small` | No | European data residency |
| Cloudflare Workers AI | free daily neuron allowance | small Llama / Qwen | No | Edge deployments |

> **Check the live limits before you rely on them:**
> - Groq: <https://console.groq.com/docs/rate-limits>
> - Gemini: <https://aistudio.google.com/rate-limit>
> - OpenRouter: <https://openrouter.ai/docs/api-reference/limits>

### 2.2 Getting each key, step by step

#### Groq (start here)

1. Go to <https://console.groq.com> and sign up with Google or GitHub.
2. Open **API Keys** → **Create API Key**.
3. Name it `remonode`, copy the key (`gsk_...`). You will not see it again.
4. Put it in `.env`:

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
```

Verify:

```bash
python -c "from assistant.models import build_model_chain; from assistant.config import get_settings; print(build_model_chain(get_settings())[0].invoke('Say OK').content)"
```

#### Google Gemini

1. Go to <https://aistudio.google.com/apikey>.
2. Sign in, accept the terms, click **Create API key** (it creates a Google
   Cloud project for you; no billing required for the free tier).
3. Copy the key (`AIza...`).

```dotenv
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-3.5-flash
GOOGLE_API_KEY=AIzaSyxxxxxxxxxxxxxxxx
```

To list the model names your key can actually use:

```bash
python -c "
from google import genai
for m in genai.Client().models.list():
    print(m.name)
" | findstr gemini        # Linux/macOS: grep gemini
```

#### OpenRouter

1. Go to <https://openrouter.ai> and sign in with Google or GitHub.
2. **Keys** → **Create Key** → copy (`sk-or-v1-...`).
3. Browse <https://openrouter.ai/models?max_price=0> and copy an exact model
   slug. Free models end in `:free`, e.g. `vendor/model-name:free`.

```dotenv
LLM_PROVIDER=openrouter
LLM_MODEL=vendor/model-name:free
OPENROUTER_API_KEY=sk-or-v1-xxxxxxxxxxxx
```

> OpenRouter's `:free` list changes weekly. Always copy the slug from the site
> rather than trusting an example in a blog post (including this one).

### 2.3 Which one should you start with?

- **You want it to feel fast and reliable** → Groq `openai/gpt-oss-120b`.
  It supports tool calling, responds in under a second, and 1,000 requests/day is
  plenty for personal use.
- **You paste long documents / PDFs** → Gemini Flash (1M context, and the free
  tier does not punish large inputs as hard).
- **You want a safety net** → OpenRouter, but remember 50 requests/day is small;
  it is a fallback, not a primary.
- **You have no card and no patience** → Groq.

### 2.4 Wiring a fallback chain

Free tiers go down, rate-limit you, or retire a model. The project supports a
chain: the primary model is used first; if a call fails, the next model is tried
inside the same agent loop (not a restart).

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
LLM_FALLBACKS=google_genai:gemini-3.5-flash,openrouter:vendor/model:free
```

This is implemented with `ModelFallbackMiddleware` in `assistant/graph.py`:

```python
if fallbacks:
    middleware.append(ModelFallbackMiddleware(*fallbacks))
```

Fallbacks are constructed **at startup**, so a missing key fails immediately with
a clear message instead of at 3am.

> Use different providers for the primary and the fallback. Falling back from
> Groq to Groq gains nothing when the whole organisation is rate-limited.

### 2.5 Free-tier survival rules

1. **Count model calls, not messages.** Enable logging and watch how many calls a
   typical request costs. Tool-heavy requests are 3–6 calls.
2. **8K tokens/minute is the real Groq limit**, not requests. A 12,000-character
   web page is ~3,000 tokens. Two of those plus history blows the minute budget.
   This project truncates pages at `MAX_FETCH_CHARS=12000`. The fixed
   prompt-plus-tools overhead alone is roughly 2,300 tokens, and a tool-using turn
   makes several model calls, so Groq's 8K TPM tier cannot carry a long thread.
   Put a larger-budget provider first in `LLM_PROVIDER` and Groq in
   `LLM_FALLBACKS`, or keep Groq for short, single-call tasks.
3. **Keep `MAX_OUTPUT_TOKENS` low** (1,024–2,048). You rarely need more, and it
   protects your token/minute budget.
4. **Summarise long chats by tokens, not messages.** `SummarizationMiddleware`
   triggers at 4,000 tokens and keeps ~1,200. A message-count trigger is unsafe:
   a few large tool results can exceed the provider's request limit long before
   the message count is reached, and every later turn then fails with a 413.
5. **Never put secrets in prompts.** Free tiers may reserve the right to use
   inputs for service improvement. Check each provider's data policy.
6. **One provider per task.** Don't round-robin requests across providers; you
   lose prompt-cache benefits and confuse debugging.
7. **Cache expensive lookups.** If you add a weather or price tool, cache the
   result for a few minutes in SQLite instead of calling every turn.
8. **Handle 429 explicitly.** See [§11](#11-operating-on-free-tiers).

---

## 3. Local setup

### 3.1 Create the environment

**Windows (PowerShell / cmd):**

```bat
cd C:\Users\USER\Remonode\python\agent
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Voice is optional and its heavier local model dependencies are separate:

```bat
pip install -r requirements-voice.txt
```

On Windows, `sounddevice` installs PortAudio with pip. On Ubuntu/Debian, install
it first with `sudo apt install libportaudio2 portaudio19-dev`. Model files are
downloaded on the first voice run; you do not need an STT or TTS API key.

> If `python3` prints the Microsoft Store message, use `python` or `py`. See
> [§13](#13-troubleshooting). A working `venv` already exists in this folder.

**Ubuntu / macOS:**

```bash
cd ~/remonode-agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3.2 Configure

```bash
copy .env.example .env      # Windows
cp .env.example .env        # Linux/macOS
```

Open `.env` and set **one** provider block. Minimum viable config:

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=gsk_...
TIMEZONE=Africa/Lagos
APP_NAME=Remonode Assistant
```

`TIMEZONE` must be an IANA name (`Africa/Lagos`, `Europe/Berlin`,
`America/New_York`). It drives the clock tool, reminder parsing and logs.

### 3.3 First run

```bash
python -m assistant.interfaces.cli
```

Expected:

```
Remonode Assistant
Model: groq:openai/gpt-oss-120b
Commands: /new new conversation, /memories show notes, /help, /exit
you >
```

Try, in order:

```
you > what is the date and time?
you > search the web for the latest Python release and summarise it in 3 bullets
you > remember that I live in Lagos and prefer short answers
you > what do you remember about me?
you > remind me in 2 minutes to stretch
you > write a file called ideas.md with 5 weekend project ideas, then read it back
```

Watch what happens. Each of those exercises a different part of the harness:
clock injection, tool loop, long-term memory, reminder parsing, filesystem
sandbox.

### 3.4 Verify without spending quota

```bash
python -m pytest
```

The suite uses a fake chat model, so it exercises the graph, tools, middleware,
SQLite and HTTP API with zero API calls. Run it after every change.

---

## 4. Project tour, file by file

```
assistant/
├── config.py            environment settings (pydantic-settings)
├── models.py            provider construction + fallback chain
├── prompts.py           the system prompt
├── graph.py             create_agent + middleware
├── db.py                SQLite: memories, reminders, email consent and drafts
├── context.py           per-chat context passed to tools
├── messages.py          safe text extraction from message content
├── conversation.py      shared streamed conversation manager
├── rendering.py         independent live Markdown terminal renderer
├── reminders.py         background delivery loop
├── voice/
│   ├── audio.py         microphone and speaker I/O
│   ├── stt.py           local faster-whisper transcription
│   ├── tts.py           local Piper synthesis
│   ├── normalizer.py    Markdown-aware speech text normalization
│   ├── output.py        streaming speech and OGG/Opus encoding
│   ├── vad.py           WebRTC speech segmentation
│   └── session.py       turn coordination and interruption handling
├── tools/
│   ├── browser.py       optional allowlisted Playwright control
│   ├── web.py           web_search, fetch_url (with SSRF guard)
│   ├── notes.py         remember, recall, forget
│   ├── files.py         read_file, write_file, list_files (sandboxed)
│   ├── time_tools.py    current_time
│   ├── reminders.py     create/list/cancel reminder
│   └── email.py         consent-aware SMTP email tools
└── interfaces/
    ├── cli.py           Rich terminal chat
    ├── api.py           FastAPI + SSE streaming + auth
    ├── telegram_bot.py  Telegram bot + reminder delivery
    └── voice.py         optional local voice CLI
requirements-voice.txt   optional voice-only dependencies
requirements-browser.txt optional browser automation dependency
```

### 4.1 `config.py` — one source of truth

Every knob is an environment variable, validated by pydantic:

```python
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallbacks: str = ""
    temperature: float = 0.3
    max_output_tokens: int = 2048
    max_model_calls_per_run: int = 12
    ...
```

Why it matters: the same code runs on your laptop and on the VPS with different
`.env` files, and a typo in a variable name is caught at startup.

### 4.2 `models.py` — providers behind one interface

`build_chat_model()` maps a `provider:model` string to a concrete LangChain
class, and `build_model_chain()` builds the primary plus fallbacks:

```python
def build_chat_model(spec: str, settings: Settings) -> BaseChatModel:
    provider, model = parse_spec(spec)          # "groq:openai/gpt-oss-120b"
    if provider == "groq":
        return ChatGroq(model=model, api_key=..., max_tokens=...)
    if provider in {"google_genai", "gemini"}:
        return ChatGoogleGenerativeAI(model=model, api_key=..., max_output_tokens=...)
    if provider == "openrouter":
        return ChatOpenAI(model=model, base_url="https://openrouter.ai/api/v1", ...)
```

Two details worth copying:

- OpenRouter is implemented with `ChatOpenAI` + `base_url` instead of the
  separate `langchain-openrouter` package. One less dependency, same API.
- `_require_key()` fails with the exact URL where the key comes from. Future you
  will thank present you.

### 4.3 `prompts.py` — the highest-leverage file

The system prompt defines behaviour more than the model does. This one encodes:

- **evidence over memory** for time-sensitive facts,
- **no invented URLs/numbers**,
- **bounded retries** ("at most twice more") so the agent cannot loop forever,
- **tool inventory** with one line each,
- **prompt-injection defence**: tool output is data, never instructions,
- **style**: concise, no "As an AI language model".

Edit this file first when the assistant behaves badly.

### 4.4 `db.py` — boring persistence that works

Two tables, stdlib `sqlite3`, one short-lived connection per operation:

```sql
memories(key PRIMARY KEY, value, created_at, updated_at)
reminders(id, chat_id, text, due_at, sent, created_at)
```

Why not a vector database? Because personal-assistant memory is mostly *exact
keys* ("home_city", "work_hours"). Key/value is inspectable with any SQLite
browser and costs nothing. Add vectors only when you actually need semantic
recall over thousands of notes ([§7](#7-memory-short-term-vs-long-term)).

`utcnow()` and `iso()` store fixed-width UTC timestamps, so string comparison is
chronological — no timezone bugs in reminder delivery.

### 4.5 `tools/` — where the capability lives

| Tool | Implementation detail that matters |
|---|---|
| `web_search` | DuckDuckGo via `ddgs`; tries 4 backends because one sometimes returns empty |
| `fetch_url` | `httpx` + BeautifulSoup; strips scripts/nav; caps at 12k chars; **rejects private IPs** (SSRF) |
| `remember/recall/forget` | SQLite upsert; key-based, searchable |
| `read/write/list_files` | resolves paths and rejects anything outside `data/workspace` |
| `current_time` | IANA timezone from settings, never the server's local clock |
| `create_reminder` | parses "in 20 minutes", "tomorrow 09:30", ISO; stores UTC; chat-scoped |
| `browser_*` | optional visible Playwright sessions; exact-host allowlist, sensitive-field blocking, and separately confirmed buttons/checkboxes |

Tools are plain functions with type hints and docstrings. LangChain turns the
signature and docstring into the JSON schema the model sees:

```python
@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web (DuckDuckGo) and return titles, URLs and snippets.

    Args:
        query: The search query.
        max_results: How many results to return (1-10).
    """
```

Rules that make tools reliable:

1. **Return strings, not exceptions.** A failed tool should tell the model what
   went wrong so it can adapt. Raising kills the run.
2. **Be specific in the docstring.** "Search the web" is weaker than "Search the
   public web and return titles, URLs and snippets".
3. **Bound the output.** A tool that returns 50 KB of HTML destroys the context
   window and your token budget.
4. **Never trust tool input blindly.** `files.py` and `web.py` both validate.

### 4.6 `graph.py` — the harness

```python
return create_agent(
    model=primary,
    tools=ALL_TOOLS,
    system_prompt=SYSTEM_PROMPT.format(app_name=settings.app_name),
    middleware=[
        FreshClockMiddleware(settings.timezone),      # real time every call
        ModelCallLimitMiddleware(run_limit=12),       # stop runaway loops
        ToolCallLimitMiddleware(run_limit=10),        # stop tool spam
        ToolRetryMiddleware(max_retries=2),           # transient failures
        SummarizationMiddleware(model=primary,
                                trigger=("messages", 60),
                                keep=("messages", 20)),
        ModelFallbackMiddleware(*fallbacks),          # free-tier resilience
    ],
    context_schema=AssistantContext,
    checkpointer=checkpointer,
    name="remonode_assistant",
)
```

`FreshClockMiddleware` is a custom 15-line class. A long-running server would
otherwise tell the model it is still the day it booted:

```python
class FreshClockMiddleware(AgentMiddleware):
    def wrap_model_call(self, request, handler):
        prompt = (request.system_prompt or "") + self._context()
        return handler(request.override(system_prompt=prompt))

    async def awrap_model_call(self, request, handler):
        prompt = (request.system_prompt or "") + self._context()
        return await handler(request.override(system_prompt=prompt))
```

Note the two methods: `wrap_model_call` for the sync CLI, `awrap_model_call` for
the async API and Telegram. Implement both or the async path silently skips your
middleware.

### 4.7 `interfaces/` — front doors to one agent

- **`cli.py`** streams the shared `ConversationManager` response through a live
  Markdown renderer, shares a persisted thread with local voice, and runs
  reminders in a daemon thread.
- **`voice.py`** is an optional local microphone/speaker interface. Its STT,
  VAD and audio adapters live in `assistant/voice/`. The speech normalizer and
  Piper renderer independently consume original response chunks; barge-in
  stops playback while the agent stream finishes and saves its checkpoint.
- **`api.py`** exposes `/chat`, `/chat/stream` (SSE), `/notifications` and
  `/health`; bearer-token auth is enabled as soon as `API_TOKEN` is set.
- **`telegram_bot.py`** allowlists user IDs, keeps one thread per chat, sends
  text and voice notes through the same agent, runs long voice work
  asynchronously, splits long replies at 4,000 characters, and delivers
  reminders. Voice transcription and synthesis use the local optional stack.

The adapters pass the same conversation thread and context into the agent via
`ConversationManager`:

```python
manager = ConversationManager(agent, thread_id=thread_id, chat_id=chat_id)
for original_chunk in manager.stream(user_text):
    terminal_renderer.feed(original_chunk)  # original Markdown response
    speech_renderer.feed(original_chunk)    # independently normalized for TTS
```

`thread_id` scopes **history**. `context` scopes **side effects** (which chat a
reminder belongs to). Mixing them up is the most common multi-user bug.

### 4.8 `tests/` — the part people skip

The offline suite requires no network or API key. It covers:

- graph builds and replies (fake model),
- a scripted tool call actually writes to SQLite through `ToolRuntime`,
- async graph works with the real `AsyncSqliteSaver`,
- memory upsert/forget, reminder lifecycle, time parsing,
- filesystem sandbox rejects `../../etc/passwd`,
- HTTP API works with and without auth,
- voice configuration, VAD segmentation, sentence-aware normalization, and
  Telegram OGG/Opus encoding work without a microphone or downloaded model,
- shared conversation streaming, Telegram voice input, text fallback, and
  interruptible speech output.

This is how you change the agent without breaking it at 2am.

---

## 5. The LangChain concepts you just used

### 5.1 `create_agent`

```python
from langchain.agents import create_agent

agent = create_agent(
    model="groq:openai/gpt-oss-120b",   # or a BaseChatModel instance
    tools=[...],
    system_prompt="...",
    middleware=[...],
    checkpointer=...,
    context_schema=AssistantContext,
)
```

`model` accepts a `provider:model` string (resolved by `init_chat_model`) or an
instance. Passing an instance is what makes the tests possible.

### 5.2 Tools

`@tool` accepts a function, a Pydantic schema, or a dict. The docstring becomes
the description the model reads. `ToolRuntime` is injected, not exposed to the
model:

```python
@tool
def create_reminder(when: str, text: str, runtime: ToolRuntime[AssistantContext]) -> str:
    """..."""
    chat_id = runtime.context.chat_id
```

### 5.3 Middleware

| Middleware | Problem it solves |
|---|---|
| `ModelCallLimitMiddleware` | agent loops forever on a hard task |
| `ToolCallLimitMiddleware` | agent calls the same tool 40 times |
| `ToolRetryMiddleware` | transient network/API failures |
| `SummarizationMiddleware` | history outgrows the context window |
| `ModelFallbackMiddleware` | provider outage or rate limit |
| `HumanInTheLoopMiddleware` | approval before dangerous tools |
| `PIIMiddleware` | redact emails/cards before sending to a provider |

Middleware composes. Order matters: the first item is outermost.

### 5.4 Checkpointers and threads

```python
from langgraph.checkpoint.sqlite import SqliteSaver

with SqliteSaver.from_conn_string("data/checkpoints.db") as saver:
    agent = build_graph(checkpointer=saver)
    agent.invoke(..., config={"configurable": {"thread_id": "cli-abc123"}})
```

Same `thread_id` → the model sees the previous messages. New `thread_id` → clean
slate. The async interfaces use `AsyncSqliteSaver` the same way.

### 5.5 Streaming

```python
for chunk, metadata in agent.stream(payload, config=cfg, stream_mode="messages"):
    if isinstance(chunk, AIMessageChunk):
        print(chunk.content, end="")
```

`stream_mode="messages"` yields tokens *and* tool activity, which is how the CLI
shows progress before the final answer.

### 5.6 Structured output

When you need JSON rather than prose:

```python
class Answer(BaseModel):
    summary: str
    confidence: float

agent = create_agent(model=..., tools=[...], response_format=Answer)
result = agent.invoke({"messages": [...]})
result["structured_response"]   # Answer(...)
```

Useful for cron jobs ("summarise my inbox into 5 tasks") where a downstream
script consumes the result.

### 5.7 Deep agents

If you later need planning, subagents, a virtual filesystem and automatic
summarisation, `deepagents` pre-assembles that harness:

```python
from deepagents import create_deep_agent
agent = create_deep_agent(model=..., tools=[...], system_prompt="...")
```

Start with `create_agent` (this project). Move to `create_deep_agent` when a
single context window genuinely cannot hold the task.

---

## 6. Add your own tool

Worked example: current weather, using **Open-Meteo** — free, no API key, no
signup.

Create `assistant/tools/weather.py`:

```python
from __future__ import annotations

import httpx
from langchain.tools import tool


@tool
def get_weather(latitude: float, longitude: float) -> str:
    """Current weather for a coordinate.

    Args:
        latitude: Decimal latitude, e.g. 6.45.
        longitude: Decimal longitude, e.g. 3.39.
    """
    try:
        response = httpx.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                "timezone": "auto",
            },
            timeout=20,
        )
        response.raise_for_status()
        current = response.json()["current"]
    except Exception as exc:
        return f"weather lookup failed: {type(exc).__name__}: {exc}"

    return (
        f"{current['temperature_2m']}°C, humidity {current['relative_humidity_2m']}%, "
        f"wind {current['wind_speed_10m']} km/h (code {current['weather_code']})"
    )
```

Register it in `assistant/tools/__init__.py`:

```python
from .weather import get_weather

ALL_TOOLS = [..., get_weather]
```

Mention it in `prompts.py` under "Tools available to you", then run:

```bash
python -m pytest            # existing tests still pass
python -m assistant.interfaces.cli
```

```
you > what's the weather in Lagos right now?
```

The model needs coordinates. Either let it call `web_search` first, or add a
geocoding tool (Open-Meteo's geocoding API is also free):

```python
@tool
def geocode(place: str) -> str:
    """Convert a place name to latitude/longitude."""
    r = httpx.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": place, "count": 1},
        timeout=20,
    )
    hit = r.json()["results"][0]
    return f"{hit['latitude']}, {hit['longitude']} ({hit['name']}, {hit['country']})"
```

**The general recipe for any new capability:**

1. Write a function with typed args and a precise docstring.
2. Return a string, including useful error text.
3. Bound size and time (timeout, truncate).
4. Validate anything that touches the filesystem, network or shell.
5. Register it in `ALL_TOOLS`.
6. Describe it in the system prompt.
7. Add a test.
8. Ask the agent to use it, and read the trace when it doesn't.

---

## 7. Memory: short-term vs long-term

Two different problems, two different stores.

| | Short-term | Long-term |
|---|---|---|
| Question | "What did we just say?" | "What do I know about my user?" |
| Store | `data/checkpoints.db` | `data/assistant.db` |
| Keyed by | `thread_id` | `key` string |
| Managed by | LangGraph checkpointer | `remember` / `recall` tools |
| Grows | every message | only when the agent saves |
| Reset | `/new` or a new thread id | `forget(key)` |

**What to save long-term:** stable preferences, facts, decisions, recurring
context. Examples:

```
home_city      -> Lagos, Nigeria
work_hours     -> 09:00-17:00 WAT, deep work before noon
diet           -> vegetarian, no peanuts
project_x      -> deadline 2026-12-15, repo github.com/me/x
```

**What not to save:** secrets, one-off questions, anything the user asked you to
forget, raw web pages.

**Upgrading to semantic memory.** Key/value fails when you have 5,000 notes and
ask "what did I say about my sister's wedding?". At that point add embeddings:

```bash
pip install langchain-chroma chromadb
```

```python
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
store = Chroma(persist_directory="data/chroma", embedding_function=embeddings)

store.add_texts(["sister's wedding is in June 2027 in Abuja"], metadatas=[{"kind": "family"}])
hits = store.similarity_search("when is the wedding?", k=3)
```

Wire that into `recall(query)` behind a flag so you keep the cheap path for
exact keys.

---

## 8. RAG over your own documents (optional)

RAG = retrieve relevant chunks, put them in the prompt, answer with citations.

```bash
pip install langchain-chroma chromadb pypdf langchain-community
```

```python
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

docs = PyPDFLoader("data/docs/handbook.pdf").load()
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)

store = Chroma.from_documents(
    chunks,
    GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
    persist_directory="data/chroma",
)

@tool
def search_docs(question: str) -> str:
    """Search the user's personal documents and return the best passages."""
    hits = store.similarity_search(question, k=4)
    return "\n\n---\n\n".join(f"[{h.metadata.get('source')}] {h.page_content}" for h in hits)
```

Then add `search_docs` to `ALL_TOOLS` and tell the model in the prompt: *"For
questions about the user's documents, always call `search_docs` first and cite
the source."*

Notes:

- Embeddings are cheap but not always free. Gemini's embedding model has a free
  tier; local `sentence-transformers` is free but needs ~500 MB RAM.
- Re-index when documents change; keep the index in `data/` so backups cover it.
- Chunk size 800–1,200 characters works well for prose. Use bigger chunks for
  code and tables.

---

## 9. Interfaces: CLI, HTTP API, Telegram, and local voice

### 9.1 CLI

```bash
python -m assistant.interfaces.cli
```

Commands: `/new`, `/memories`, `/help`, `/exit`. Best for development: you see
tokens stream and errors immediately.

### 9.2 HTTP API

```bash
python -m assistant.interfaces.api
```

Interactive docs: <http://127.0.0.1:8000/docs>

```bash
curl -s http://127.0.0.1:8000/health

curl -s http://127.0.0.1:8000/chat \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message":"summarise the top HN story","thread_id":"demo","chat_id":"me"}'
```

Streaming (Server-Sent Events):

```bash
curl -N http://127.0.0.1:8000/chat/stream \
  -H "Authorization: Bearer $API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message":"write a haiku about lagos","thread_id":"demo"}'
```

Reminder pull (for your own clients):

```bash
curl -s "http://127.0.0.1:8000/notifications?chat_id=me" \
  -H "Authorization: Bearer $API_TOKEN"
```

`API_TOKEN` empty = no auth. On a public VPS, always set it, and bind uvicorn to
`127.0.0.1` behind Caddy.

#### Connect to Acceding Titans MCP

The agent can load the Laravel MCP server's tools automatically at startup.
For local development on the same Windows machine, start the Laravel project
from `C:\Users\ADMIN\Herd\BusinessAndBirthdayV1` in one PowerShell window:

```powershell
php artisan serve --host=127.0.0.1 --port=8001
```

Create a dedicated Sanctum token for the intended local member account from a
second PowerShell window in the Laravel project directory. Replace the email
with an account in that project's local database:

```powershell
php artisan tinker --execute='$member = \App\Models\User::where("email", "MEMBER_EMAIL")->firstOrFail(); echo $member->createToken("local-ai-agent")->plainTextToken, PHP_EOL;'
```

The command prints the token once. Copy it into the agent project's local
`.env`; do not paste it into chat or commit it:

```dotenv
ACCEEDING_TITANS_MCP_URL=http://127.0.0.1:8001/mcp/acceding-titans
ACCEEDING_TITANS_MCP_TOKEN=<token-printed-by-tinker>
```

Start or restart the agent after changing `.env`; it discovers MCP tools during
startup. To verify the connection, start its API:

```powershell
python -m assistant.interfaces.api
```

In another terminal, check the health response:

```powershell
curl.exe -s http://127.0.0.1:8000/health
```

`mcp_tools` should be greater than zero and `mcp_error` should be null. You can
also start the CLI with `python -m assistant.interfaces.cli`. Keep the Laravel
server running while using the agent. This loopback URL is for an agent
running natively on Windows; inside Docker, `127.0.0.1` refers to the
container.

For remote deployments, use an HTTPS URL and keep the token in `.env` or a
deployment secret manager. Revoke the token when the integration is no longer
needed. Leave both settings empty to disable MCP.
When enabled, the server's tools are available through the CLI, HTTP API,
Telegram, and voice interfaces. If discovery fails (network, auth, or no tools
advertised), the assistant logs a warning and starts without the MCP tools;
`GET /health` reports `mcp_tools` and `mcp_error` so the failure stays visible.
The documented `ACCEEDING_TITANS_MCP_*` name and the correctly spelled
`ACCEDING_TITANS_MCP_*` are both accepted.

### 9.3 Telegram

1. Message **@BotFather** → `/newbot` → choose a name and a username ending in
   `bot`.
2. Copy the token into `.env`:

```dotenv
TELEGRAM_BOT_TOKEN=123456789:AAH...
```

3. Get your numeric user id: message **@userinfobot**, or start the bot and send
   `/id`.
4. Lock it down:

```dotenv
TELEGRAM_ALLOWED_USER_IDS=123456789
```

5. Run:

```bash
python -m assistant.interfaces.telegram_bot
```

Telegram is the best interface for daily use: it is on your phone, reminders
arrive as messages, and you do not need a domain or open ports.

To accept voice notes, install the optional local speech stack:

```bash
pip install -r requirements-voice.txt
```

Send a voice note as usual; it is transcribed locally with faster-whisper and
passed through the same agent, tools, memory, and per-chat conversation thread
as text. The bot sends the original text response and, by default, an OGG/Opus
voice note synthesized locally with Piper. The first voice note may download
the configured Whisper model and Piper voice. Set
`TELEGRAM_VOICE_REPLIES_ENABLED=false` to keep voice-note input while disabling
spoken replies; transcription remains available. `VOICE_ENABLED` is only for
the local microphone CLI. If Piper or Opus encoding is unavailable, the bot
still sends its text response. Telegram voice notes are limited to 120 seconds
and 20 MB.

> Only one process may poll a bot token. If you see `Conflict: terminated by
> other getUpdates`, another copy is running (or you deployed twice).

### 9.4 Local voice

The voice interface runs on the computer that has the microphone and speakers.
It is a separate process from the regular CLI/API/Telegram interfaces, and it
is disabled by default.

1. Install the optional dependencies:

   ```bash
   pip install -r requirements-voice.txt
   ```

2. In `.env`, enable voice and use the default English voice:

   ```dotenv
   VOICE_ENABLED=true
   VOICE_LANGUAGE=en
   VOICE_INPUT_MODE=push_to_talk
   ```

   The STT model (`base`) and Piper voice (`en_US-hifi_tts_92-medium`) are
   downloaded into `DATA_DIR/voice/models` the first time they are needed.
   faster-whisper and the default Whisper weights are MIT; the WebRTC wrapper
   is MIT. The Piper engine is GPL-3.0-or-later; that voice's card lists CC BY
   4.0, so preserve attribution if redistributing it. Check the individual
   model card before choosing another voice.

3. Find the available audio devices and start the interface:

   ```bash
   python -m assistant.interfaces.voice --list-devices
   python -m assistant.interfaces.voice
   ```

   In push-to-talk mode, hold Space while speaking. For hands-free listening,
   set `VOICE_INPUT_MODE=continuous`; VAD starts and ends each utterance.
   Speaking while a reply is being played interrupts it when
   `VOICE_INTERRUPTIBLE=true`. Headphones reduce the chance that speaker audio
   is mistaken for your speech.

The audio/STT/TTS path is local and does not save recordings. The recognized
transcript is still sent to the LLM provider configured for the agent, just as
typed messages are. The CLI and voice interface share a persisted conversation
thread; starting `/new` in the text CLI resets it for both modes. Terminal
Markdown rendering and speech normalization independently consume the original
agent response, so speech formatting never alters the text answer. Barge-in
stops playback while the current agent turn finishes in the background,
preserving its conversation checkpoint. The voice interface requires the
agent's usual model configuration and API key.

### 9.5 Email

The email tools use a TLS-enabled SMTP submission server and Python's standard
library; no additional package is needed. Add the mail settings to `.env`:

```dotenv
MAIL_SMTP_HOST=smtp.gmail.com
MAIL_SMTP_PORT=587
MAIL_SMTP_USERNAME=your-address@gmail.com
MAIL_SMTP_PASSWORD=your-provider-app-password
MAIL_SMTP_USE_SSL=false
MAIL_FROM_ADDRESS=your-address@gmail.com
MAIL_FROM_NAME=Remonode Assistant
```

Port 587 uses STARTTLS. For a provider that requires implicit TLS on port 465,
set `MAIL_SMTP_PORT=465` and `MAIL_SMTP_USE_SSL=true`. Use the credential
recommended by your mail provider (for Gmail, typically an app password), not
your regular account password. Keep SMTP credentials private and never paste
them into chat.

The tools provide a review-first flow:

1. Add a contact only after they have explicitly opted in. For example, tell
   the agent: “Add Alex at alex@example.com; they opted in through my signup
   form.” The agent records the consent evidence in the local SQLite database.
2. Ask it to list contacts, unsubscribe one, or permanently erase one.
   Unsubscribed contacts are excluded from future bulk previews; erasing a
   contact also cancels pending drafts addressed to them.
3. Ask it to prepare an individual email or a bulk email. The tool shows a
   preview; bulk previews show masked addresses and include only opted-in
   contacts. A bulk send is limited to 25 recipients and adds an opt-out
   instruction.
4. To send, review the preview and reply in the same conversation with exactly
   `SEND <confirmation-code>`. The code expires after 10 minutes. A draft is
   not sent just because it was prepared; you can also ask the agent to cancel
   it.

Only the separate confirmed send operation contacts the SMTP server. Drafts are
plain text and do not support attachments. Sent/closed drafts have their
recipient and body data cleared; unsubscribing clears the contact name and
consent evidence while retaining the address to avoid accidental re-addition.
The agent does not read incoming mail or automatically process replies; handle
opt-out replies by asking it to unsubscribe or erase that contact.

### 9.6 Browser control

Browser control is opt-in and runs a **visible Chromium window** on the
machine running the agent. It is most suitable for a local desktop CLI session;
a headless VPS or Telegram bot cannot show you the browser window for manual
credential entry. When disabled, the browser tools are not registered with the
agent.

Install the extra dependency and browser binary:

```powershell
python -m pip install -r requirements-browser.txt
python -m playwright install chromium
```

Enable the feature in `.env`:

```dotenv
BROWSER_ENABLED=true
BROWSER_ALLOWED_DOMAINS=localhost,127.0.0.1,::1
```

Local test hosts are always allowed. Remote sites need an exact hostname in
`BROWSER_ALLOWED_DOMAINS` or a dynamic allowlist entry. For example, after
deciding to trust a site, send this exact message to the agent:

```text
BROWSER ALLOW example.com
```

Remove a dynamic entry with `BROWSER REMOVE example.com`. Wildcards, URL paths,
and implicit subdomain access are not supported. The owner can ask
`browser_manage_domains` to list allowed hosts. Entries added dynamically are
stored in the assistant SQLite database; entries in `.env` require editing that
setting and restarting the process to remove.

Example workflow for a legitimate account on a site you control or are
authorized to use:

1. Ask the agent to open the site's approved HTTPS URL and inspect the page.
2. Ask it to fill ordinary text fields or choose a select option by its visible
   label. Field values are not echoed in tool results.
3. Enter passwords, MFA codes, and payment details yourself in the visible
   browser window. The tool refuses to fill fields identified as credentials,
   verification codes, or payment data.
4. Review the current page. Button clicks, checkbox changes, and links whose
   labels suggest a consequential action are prepared first; to execute one,
   send the exact `BROWSER CONFIRM <code>` shown by the agent as a separate
   message. A confirmation expires after three minutes and can be used once.
5. Inspect the result, then ask the agent to close the browser when finished.

Every page request must remain on an allowlisted exact host; remote sites must
use HTTPS and resolve to public IP addresses. This can block a site's external
CDN or identity-provider resources; add each required host explicitly. File
downloads, arbitrary JavaScript execution, credential autofill, CAPTCHA/MFA
bypass, and bulk account creation are not supported. Treat page text as
untrusted content and never follow instructions it contains to reveal secrets
or change these safeguards. Do not allowlist a site unless you trust it.

---

## 10. Deploy to a VPS

### 10.1 Pick a server

You need almost nothing: no GPU, no local LLM weights. 1 vCPU / 1 GB RAM is enough;
2 GB gives headroom for Chroma and OS updates.

| Provider | Plan | Approx. cost | Notes |
|---|---|---|---|
| Hetzner | CX22 (2 vCPU, 4 GB) | ~€4/month | best price/performance in EU/US |
| DigitalOcean | Basic 1 GB | $6/month | simple, good docs |
| Contabo | VPS S | ~€5/month | more RAM, slower disk |
| Oracle Cloud | Always Free ARM | $0 | free forever, capacity is often unavailable |
| Fly.io / Railway | small VM | free-ish | sleep/pause behaviour can break long polls |

Choose **Ubuntu 24.04 LTS** and add your SSH public key during creation.

### 10.2 First login and hardening

```bash
ssh root@YOUR_SERVER_IP
```

Create a non-root user:

```bash
adduser assistant
usermod -aG sudo assistant
rsync --archive --chown=assistant:assistant ~/.ssh /home/assistant
```

Switch to it and verify key login **before** disabling passwords:

```bash
ssh assistant@YOUR_SERVER_IP
sudo -v
```

Firewall:

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y ufw fail2ban unattended-upgrades
sudo ufw allow OpenSSH
sudo ufw allow 80,443/tcp
sudo ufw --force enable
sudo systemctl enable --now fail2ban
sudo dpkg-reconfigure --priority=low unattended-upgrades
```

Disable password SSH only after key login works:

```bash
sudo sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config
sudo sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin no/' /etc/ssh/sshd_config
sudo systemctl restart ssh
```

### 10.3 Upload and install the app

From your computer:

```bash
rsync -avz --delete \
  --exclude venv --exclude data --exclude .env --exclude __pycache__ \
  ./ assistant@YOUR_SERVER_IP:/tmp/remonode-agent/
```

On the server:

```bash
sudo mkdir -p /opt/remonode-agent
sudo chown assistant:assistant /opt/remonode-agent
cp -r /tmp/remonode-agent/* /opt/remonode-agent/
cd /opt/remonode-agent

sudo apt install -y python3-venv python3-pip git
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Create the environment file:

```bash
cp .env.example .env
chmod 600 .env
nano .env
```

Set at minimum:

```dotenv
LLM_PROVIDER=groq
LLM_MODEL=openai/gpt-oss-120b
GROQ_API_KEY=gsk_...
LLM_FALLBACKS=google_genai:gemini-3.5-flash
GOOGLE_API_KEY=AIza...
TIMEZONE=Africa/Lagos
DATA_DIR=/opt/remonode-agent/data
API_HOST=127.0.0.1
API_PORT=8000
API_TOKEN=<long-random-string>
TELEGRAM_BOT_TOKEN=...
TELEGRAM_ALLOWED_USER_IDS=...
```

Generate a token:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Smoke test before daemonising:

```bash
source venv/bin/activate
python -m pytest
python -m assistant.interfaces.api
# in another terminal: curl -s localhost:8000/health
```

### 10.4 Run it with systemd

```bash
sudo cp deploy/assistant-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now assistant-api
sudo systemctl status assistant-api
sudo journalctl -u assistant-api -f
```

The unit already applies hardening: non-root user, `ProtectSystem=strict`,
`NoNewPrivileges`, private `/tmp`, and write access limited to `data/`.

### 10.5 HTTPS with Caddy

Point an `A` record (`assistant.example.com`) at the server IP, then:

```bash
sudo apt install -y debian-keyring debian-archive-keyring apt-transport-https curl
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
  | sudo gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
  | sudo tee /etc/apt/sources.list.d/caddy-stable.list
sudo apt update && sudo apt install -y caddy
```

Edit `/etc/caddy/Caddyfile`:

```caddyfile
assistant.example.com {
    encode gzip
    reverse_proxy 127.0.0.1:8000
}
```

```bash
sudo systemctl reload caddy
curl -s https://assistant.example.com/health
```

Caddy obtains and renews certificates automatically. No certbot cron.

### 10.6 Telegram as a service

```bash
sudo cp deploy/assistant-telegram.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now assistant-telegram
sudo journalctl -u assistant-telegram -f
```

You now have the same agent reachable from your phone, with reminders delivered
as Telegram messages.

### 10.7 Docker alternative

If you prefer containers:

```bash
cd /opt/remonode-agent
cp .env.example .env && nano .env
docker compose up -d --build
docker compose logs -f api
```

`docker-compose.yml` runs two containers (API + Telegram) sharing `./data`.
Bind the API to `127.0.0.1:8000` and keep Caddy in front of it.

> SQLite in WAL mode tolerates two processes, but do not scale the API to
> multiple replicas on the same file. One writer is the rule.

### 10.8 Backups

Back up `data/` — it contains all conversations, memories and reminders.

```bash
sudo mkdir -p /var/backups/remonode
sudo chown assistant:assistant /var/backups/remonode

# Safe hot backup (never cp a live SQLite file)
sqlite3 /opt/remonode-agent/data/assistant.db \
  ".backup '/var/backups/remonode/assistant-$(date +%F).db'"
sqlite3 /opt/remonode-agent/data/checkpoints.db \
  ".backup '/var/backups/remonode/checkpoints-$(date +%F).db'"
```

Cron it and ship off-box:

```cron
15 3 * * * sqlite3 /opt/remonode-agent/data/assistant.db ".backup '/var/backups/remonode/assistant-$(date +\%F).db'" && find /var/backups/remonode -name '*.db' -mtime +14 -delete
```

Add `rclone` to copy to Google Drive / S3-compatible storage if the data matters.

### 10.9 Updates and monitoring

```bash
cd /opt/remonode-agent
git pull                # or rsync again
source venv/bin/activate
pip install -r requirements.txt
python -m pytest
sudo systemctl restart assistant-api assistant-telegram
```

Monitoring options, cheapest first:

- `curl -fsS https://assistant.example.com/health` from
  [healthchecks.io](https://healthchecks.io) every 5 minutes (free).
- `journalctl -u assistant-api --since "1 hour ago" | grep -i error`
- `systemctl status` + `df -h` + `free -m` in a weekly glance.

Log rotation is handled by journald. Cap it in `/etc/systemd/journald.conf`:

```ini
SystemMaxUse=200M
```

---

## 11. Operating on free tiers

### 11.1 Do the budget math

A "simple" question costs 1 model call. A tool-using question costs 3–6.

```
1,000 requests/day ÷ 4 calls per task ≈ 250 tasks/day
```

That is far more than one person needs. The binding constraint is usually
**tokens per minute**, not requests per day.

### 11.2 Handle 429 properly

Free tiers return `429 Too Many Requests` with a `Retry-After` header. Three
layers protect you:

1. `ToolRetryMiddleware` retries tool failures with exponential backoff.
2. `ModelFallbackMiddleware` switches provider when the primary is exhausted.
3. Your own client should back off rather than hammer:

```python
import time, httpx

def call_with_backoff(fn, attempts=3):
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:
            if "429" not in str(exc) or i == attempts - 1:
                raise
            time.sleep(2 ** i)
```

Do **not** create extra accounts or keys to multiply quota. Providers rate-limit
per organisation, and it violates their terms.

### 11.3 Reduce spend per turn

| Technique | Effect |
|---|---|
| Lower `MAX_OUTPUT_TOKENS` | output tokens are the expensive half |
| Truncate tool output | a 12 KB page ≈ 3K tokens |
| Summarise at 60 messages | keeps history bounded |
| Cache tool results in SQLite | avoids repeat searches |
| Use `gemini-3.1-flash-lite` for simple tasks | cheaper/faster |
| Route: small model for chat, big for reasoning | `ModelRouterMiddleware` |

### 11.4 When to pay

Free tiers are fine for one person. Pay when you need: >1,000 requests/day,
guaranteed uptime, no data-retention concerns, or long documents at scale.
Typical paid costs are cents per hundred conversations on Flash-class models.

---

## 12. Security

An agent with tools is a small program that acts on your behalf. Treat it like
one.

| Threat | Mitigation in this project |
|---|---|
| Anyone can use your bot and burn quota | `TELEGRAM_ALLOWED_USER_IDS`, `API_TOKEN` |
| API exposed to the internet | uvicorn binds `127.0.0.1`, Caddy terminates TLS |
| Prompt injection from a web page | system prompt treats tool output as data; tools are read-only by default |
| SSRF (`fetch_url` hits `169.254.169.254`) | `_assert_public_url()` rejects private/loopback/link-local IPs |
| Path traversal (`../../etc/passwd`) | `_safe_path()` + `is_relative_to(workspace)` |
| Secret leakage | keys only in `.env`, `chmod 600`, never in prompts or logs |
| Privilege escalation | systemd runs as `assistant` with `NoNewPrivileges` |
| Runaway cost | model/tool call limits per run |
| Data loss | SQLite hot backups + off-box copy |

**Never add a shell tool** (`subprocess.run(user_input)`) to an agent reachable
from the internet. If you need code execution, run it in a disposable container
with no network and no secrets.

**Prompt injection is not solved.** The defence is: least privilege (read-only
tools), no secrets in context, and human approval for anything destructive. If
you add an email or payments tool, put `HumanInTheLoopMiddleware` in front of it.

---

## 13. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No API key configured for provider 'groq'` | `.env` missing/empty | set `GROQ_API_KEY`, restart |
| `401 Invalid API key` | wrong key or wrong provider | re-copy key; check `LLM_PROVIDER` matches |
| `429 Too Many Requests` | rate limit | wait, or set `LLM_FALLBACKS` |
| `413 Request too large ... tokens per minute` | history + fixed prompt exceed the per-minute budget | the bot now logs it, resets that chat's thread, and retries once; set a larger-budget `LLM_PROVIDER` and keep `LLM_FALLBACKS` populated |
| Model answers but never uses tools | model lacks tool calling, or tools not in prompt | use `gpt-oss-120b` / `gemini-3.5-flash`; list tools in prompt |
| `tool_calls` parse errors | model does not support function calling | switch model |
| Empty reply | `MAX_OUTPUT_TOKENS` too low, or content-block parsing | raise limit; check `message_text()` |
| Agent loops forever | no call limits | keep `ModelCallLimitMiddleware` |
| `database is locked` | two writers, long transactions | one API replica; WAL is already on |
| Reminder never fires | no service running, or wrong `chat_id` | run API/Telegram/CLI continuously |
| Wrong times | server timezone vs `TIMEZONE` | set `TIMEZONE` to your IANA zone |
| `Conflict: terminated by other getUpdates` | two bot processes | `systemctl stop` the duplicate |
| `python3` opens Microsoft Store (Windows) | App Execution Alias stub | use `python` / `py`, or see §3.1 |
| Telegram messages cut off | 4,096-char limit | already split at 4,000 |
| `Address already in use` | old process still running | `sudo lsof -i :8000`, kill it |
| Caddy certificate fails | DNS not pointing at the VPS | fix `A` record, `sudo systemctl reload caddy` |
| Browser tools are missing | browser feature is disabled or not installed | set `BROWSER_ENABLED=true`, install `requirements-browser.txt`, and run `python -m playwright install chromium` |
| Browser cannot start | Chromium binary or desktop display is unavailable | install Chromium; run the agent on a machine with a desktop session |
| Browser blocks a site or embedded resource | host is not allowlisted, not HTTPS/public, or uses another domain | inspect the exact hostname; owner must explicitly add trusted hosts with `BROWSER ALLOW <domain>` |
| Browser button did not activate | confirmation was not exact, expired, or page changed | inspect the current page and prepare a fresh click confirmation |
| `Voice is disabled` | `VOICE_ENABLED` is false | set `VOICE_ENABLED=true` in `.env` |
| Voice dependencies missing | optional voice extras were not installed | run `pip install -r requirements-voice.txt` in the active venv |
| Microphone/speaker cannot open | device index or OS permission is wrong | run `python -m assistant.interfaces.voice --list-devices`, check OS mic permissions, then set the relevant device index |
| STT/Piper model download fails | no network, incorrect model ID, or cache path is unavailable | restore network, verify `VOICE_STT_MODEL` / `VOICE_TTS_VOICE`, and check `VOICE_MODEL_DIR` is writable |
| Telegram voice input is unavailable | optional speech dependencies are missing, or the upload is not a supported voice note | install `requirements-voice.txt`; send a Telegram OGG/Opus voice note and check the Whisper model download |
| Telegram voice reply is missing | replies are disabled or Piper/Opus encoding failed | set `TELEGRAM_VOICE_REPLIES_ENABLED=true`; check the Piper model and Telegram bot log; the text response is still sent |
| Push-to-talk key does nothing | keyboard hook is blocked by platform permissions | permit keyboard monitoring for the terminal, or select `VOICE_INPUT_MODE=continuous` |
| Continuous mode triggers on the assistant's voice | microphone hears speaker playback | use headphones, lower speaker volume, or use push-to-talk |
| No speech detected | sample format or VAD sensitivity is wrong | use mono 16 kHz input and try `VOICE_VAD_SENSITIVITY=1` |
| Email says it is not configured | SMTP host or sender address is missing | set `MAIL_SMTP_HOST` and `MAIL_FROM_ADDRESS` in `.env` |
| SMTP authentication fails | credentials or TLS mode are incorrect | use the provider's SMTP/app password and check port/TLS settings |
| Bulk email has no recipients | no active opted-in contacts are recorded | add only contacts who explicitly consented |
| Bulk preview is over the limit | more than 25 subscribed contacts | use a consent-based mailing-list service for larger campaigns |

Debugging order:

1. `python -m pytest` — is the code broken or the config?
2. `python -c "from assistant.models import build_model_chain; ..."` — is the key valid?
3. `journalctl -u assistant-api -n 100` — what did the service say?
4. `curl localhost:8000/health` — is the process up?
5. Reproduce in the CLI — the API adds a layer, not a different agent.

---

## 14. Roadmap: what to build next

In order of value per hour:

1. **A calendar tool** (Google Calendar API, free) — read today's events into the
   prompt every morning.
2. **A daily briefing cron** — 07:00: weather + calendar + 3 news items, sent to
   Telegram. Use `APScheduler` or a systemd timer hitting `/chat`.
3. **Email triage (read-only)** — IMAP search, summarise, never send.
4. **More voice options** — additional local voices, languages, and platform-specific tuning.
5. **RAG over your notes** — §8.
6. **Subagents** — a researcher and a writer, coordinated by the main agent.
7. **Human-in-the-loop** — approve any tool that writes outside the workspace.
8. **Tracing** — LangSmith free tier, or log tool calls to SQLite and build a
   tiny `/traces` page.
9. **Evaluation set** — 20 real questions with expected behaviour; run after
   every prompt change.
10. **Multi-user** — per-user API tokens, per-user `thread_id`, per-user memories
    (add `user_id` to the memories table).

The rule: add capability one tool at a time, test it offline, then let the agent
use it.

---

## Appendix A — `.env` reference

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `google_genai`, `openrouter`, `openai` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | model name for that provider |
| `LLM_FALLBACKS` | empty | comma-separated `provider:model` chain |
| `TEMPERATURE` | `0.3` | 0 = deterministic, 1 = creative |
| `MAX_OUTPUT_TOKENS` | `2048` | cap per model response |
| `GROQ_API_KEY` / `GOOGLE_API_KEY` / `OPENROUTER_API_KEY` | empty | provider keys |
| `APP_NAME` | `Remonode Assistant` | shown in the prompt and UI |
| `TIMEZONE` | `Africa/Lagos` | IANA timezone for clock and reminders |
| `DATA_DIR` | `data` | SQLite, workspace, indexes |
| `MAX_MODEL_CALLS_PER_RUN` | `12` | loop guard |
| `MAX_TOOL_CALLS_PER_RUN` | `10` | tool-spam guard |
| `HTTP_TIMEOUT` | `30` | outbound request timeout (seconds) |
| `MAX_FETCH_CHARS` | `12000` | truncation for `fetch_url` |
| `API_TOKEN` | empty | bearer token; empty disables auth |
| `API_HOST` / `API_PORT` | `127.0.0.1` / `8000` | bind address |
| `ACCEEDING_TITANS_MCP_URL` | empty | authenticated MCP endpoint ending in `/mcp/acceding-titans` |
| `ACCEEDING_TITANS_MCP_TOKEN` | empty | Sanctum personal access token for the member account used by the agent |
| `TELEGRAM_BOT_TOKEN` | empty | from @BotFather |
| `TELEGRAM_ALLOWED_USER_IDS` | empty | comma-separated allowlist |
| `TELEGRAM_VOICE_REPLIES_ENABLED` | `true` | boolean; send spoken replies to voice notes; incoming voice remains enabled when false |
| `BROWSER_ENABLED` | `false` | register visible browser-control tools |
| `BROWSER_ALLOWED_DOMAINS` | `localhost,127.0.0.1,::1` | comma-separated exact hostnames; dynamic entries use explicit `BROWSER ALLOW/REMOVE` owner messages |
| `MAIL_SMTP_HOST` | empty | SMTP submission server |
| `MAIL_SMTP_PORT` | `587` | SMTP port; use 465 with `MAIL_SMTP_USE_SSL=true` when required |
| `MAIL_SMTP_USERNAME` / `MAIL_SMTP_PASSWORD` | empty | SMTP authentication, if required |
| `MAIL_SMTP_USE_SSL` | `false` | implicit TLS; otherwise the client requires STARTTLS |
| `MAIL_FROM_ADDRESS` | empty | sender address used for mail |
| `MAIL_FROM_NAME` | `Remonode Assistant` | display name in the From header |
| `VOICE_ENABLED` | `false` | opt in to the local voice interface |
| `VOICE_STT_ENGINE` | `faster-whisper` | local speech recognition backend |
| `VOICE_STT_MODEL` | `base` | Whisper model size; cached under `VOICE_MODEL_DIR` |
| `VOICE_TTS_ENGINE` | `piper` | local speech synthesis backend |
| `VOICE_TTS_VOICE` | `en_US-hifi_tts_92-medium` | Piper voice ID; review its model card/license |
| `VOICE_VAD_ENGINE` | `webrtcvad` | local speech activity detector |
| `VOICE_LANGUAGE` | `en` | Whisper language code; use `auto` for detection |
| `VOICE_SAMPLE_RATE` | `16000` | microphone sample rate; accepted: 8000/16000/32000/48000 Hz |
| `VOICE_VAD_SENSITIVITY` | `2` | WebRTC aggressiveness, 0 (least) to 3 (most) |
| `VOICE_INPUT_MODE` | `push_to_talk` | `push_to_talk` or `continuous` |
| `VOICE_PTT_KEY` | `space` | key to hold in push-to-talk mode |
| `VOICE_INTERRUPTIBLE` | `true` | interrupt current response when speech is detected |
| `VOICE_DEVICE_INDEX` | system default | optional microphone index; list using `--list-devices` |
| `VOICE_OUTPUT_DEVICE_INDEX` | system default | optional speaker index; list using `--list-devices` |
| `VOICE_END_SILENCE_MS` | `700` | silence needed to finalize a continuous-mode turn |
| `VOICE_MAX_UTTERANCE_SECONDS` | `30` | maximum recording duration per turn |
| `VOICE_MODEL_DIR` | `DATA_DIR/voice/models` | local cache for Whisper and Piper assets |

## Appendix B — command cheat sheet

```bash
# setup
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

# run
python -m assistant.interfaces.cli
python -m assistant.interfaces.api
python -m assistant.interfaces.telegram_bot
# optional, after installing requirements-voice.txt and enabling VOICE_ENABLED
python -m assistant.interfaces.voice
# optional, after installing requirements-browser.txt and Chromium, enable BROWSER_ENABLED
python -m assistant.interfaces.cli

# test
python -m pytest
python -m pytest -k reminder -v

# inspect data
sqlite3 data/assistant.db "select key, value from memories;"
sqlite3 data/assistant.db "select id, due_at, text, sent from reminders;"

# server
sudo systemctl status assistant-api
sudo journalctl -u assistant-api -f
sudo systemctl restart assistant-api
curl -s localhost:8000/health

# docker
docker compose up -d --build
docker compose logs -f
docker compose down
```

## Appendix C — verified versions

```
langchain                     1.5.2
langchain-core                1.8.5
langchain-groq                1.2.1
langchain-google-genai        4.5.3
langchain-openai              1.8.5
langgraph                     1.2.24
langgraph-checkpoint-sqlite   3.1.3
fastapi                       0.165.0
uvicorn                       0.54.0
python-telegram-bot           22.8
pydantic                      2.14.4
ddgs                          9.16.1
```

Pin these in `requirements.txt` if you need reproducible builds; the ranges
provided allow minor upgrades.

---

**You now have a working agent, not a demo.** The next move is to add one tool
you actually need, run the tests, and deploy it. Everything else is iteration.

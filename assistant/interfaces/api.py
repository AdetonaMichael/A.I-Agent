from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager, suppress

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from ..config import get_settings
from ..context import AssistantContext
from ..db import get_db, init_db
from ..graph import build_graph
from ..messages import message_text
from ..mcp import load_mcp_tools_safe
from ..metrics import TurnMetrics
from ..observability import configure_logging, install_exception_hooks
from ..tools.browser import close_browser_sessions

logger = logging.getLogger(__name__)
settings = get_settings()


def _telegram_heartbeat_age() -> float | None:
    path = settings.data_dir / "telegram.heartbeat"
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging("api")
    install_exception_hooks(asyncio.get_running_loop())
    app.state.started_at = time.time()

    settings.ensure_dirs()
    init_db(settings.memory_db)

    # The Acceding Titans tools are optional. A network or auth problem with
    # the MCP server must not stop the assistant from serving requests.
    mcp_tools, mcp_error = await load_mcp_tools_safe(settings)

    app.state.mcp_tools = len(mcp_tools)
    app.state.mcp_error = mcp_error

    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
        app.state.agent = build_graph(
            settings=settings,
            checkpointer=saver,
            extra_tools=mcp_tools,
        )
        app.state.ready = True
        try:
            yield
        finally:
            app.state.ready = False
            await asyncio.to_thread(close_browser_sessions)


app = FastAPI(title=settings.app_name, version="1.0.0", lifespan=lifespan)


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled API error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


async def require_token(authorization: str | None = Header(default=None)) -> None:
    if not settings.api_token:
        return
    if authorization != f"Bearer {settings.api_token}":
        raise HTTPException(status_code=401, detail="Invalid or missing bearer token")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    thread_id: str | None = Field(default=None, max_length=128)
    chat_id: str = Field(default="api", max_length=128)


class ChatResponse(BaseModel):
    reply: str
    thread_id: str


@app.get("/health")
async def health() -> dict[str, object]:
    db_ok = True
    last_turn: dict[str, object] | None = None
    try:
        row = get_db().last_turn()
        if row is not None:
            last_turn = {
                "at": row.get("at"),
                "interface": row.get("interface"),
                "model": row.get("model"),
                "input_tokens": row.get("input_tokens"),
                "output_tokens": row.get("output_tokens"),
                "latency_ms": row.get("latency_ms"),
                "tool_calls": row.get("tool_calls"),
                "fallback_used": bool(row.get("fallback_used")),
                "success": bool(row.get("success")),
                "error_type": row.get("error_type"),
            }
    except Exception:
        db_ok = False
        logger.exception("Health check could not read the database")

    heartbeat_age = _telegram_heartbeat_age()
    reasons: list[str] = []
    if not db_ok:
        reasons.append("database unavailable")
    if settings.acceding_titans_mcp_url:
        if not getattr(app.state, "mcp_tools", 0):
            reasons.append("MCP tools unavailable")
        if getattr(app.state, "mcp_error", None):
            reasons.append("MCP error")
    if settings.telegram_bot_token:
        if heartbeat_age is None:
            reasons.append("Telegram heartbeat missing")
        elif heartbeat_age > 120:
            reasons.append(f"Telegram heartbeat stale ({int(heartbeat_age)}s)")

    started_at = getattr(app.state, "started_at", None)
    return {
        "status": "ok" if getattr(app.state, "ready", False) else "starting",
        "degraded": bool(reasons),
        "degraded_reasons": reasons,
        "app": settings.app_name,
        "model": settings.describe_model(),
        "mcp_configured": bool(settings.acceding_titans_mcp_url),
        "mcp_tools": getattr(app.state, "mcp_tools", 0),
        "mcp_error": getattr(app.state, "mcp_error", None),
        "telegram_configured": bool(settings.telegram_bot_token),
        "telegram_heartbeat_age_seconds": (
            round(heartbeat_age, 1) if heartbeat_age is not None else None
        ),
        "uptime_seconds": (
            round(time.time() - started_at, 1) if started_at is not None else None
        ),
        "db_ok": db_ok,
        "last_turn": last_turn,
    }


@app.get("/stats", dependencies=[Depends(require_token)])
async def stats(hours: int = Query(default=24, ge=1, le=24 * 30)) -> dict[str, object]:
    """Aggregate recent turn cost and reliability. Never includes message text."""
    return get_db().turn_stats(hours=hours)


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_token)])
async def chat(request: ChatRequest) -> ChatResponse:
    thread_id = request.thread_id or uuid.uuid4().hex
    metrics = TurnMetrics(
        interface="api",
        chat_id=request.chat_id,
        primary_model=settings.describe_model(),
    )
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [metrics]}
    try:
        result = await asyncio.wait_for(
            app.state.agent.ainvoke(
                {"messages": [{"role": "user", "content": request.message}]},
                config=config,
                context=AssistantContext(chat_id=request.chat_id),
            ),
            timeout=settings.turn_timeout_seconds,
        )
        metrics.observe_message(result["messages"][-1])
        metrics.finish(success=True)
    except TimeoutError as exc:
        metrics.finish(success=False, error=exc)
        logger.error("Chat timed out after %.0fs", settings.turn_timeout_seconds)
        raise HTTPException(
            status_code=504,
            detail="The request timed out. Please try a shorter request.",
        ) from exc
    except Exception as exc:
        metrics.finish(success=False, error=exc)
        logger.exception("Chat request failed")
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc

    return ChatResponse(reply=message_text(result["messages"][-1]), thread_id=thread_id)


@app.post("/chat/stream", dependencies=[Depends(require_token)])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    thread_id = request.thread_id or uuid.uuid4().hex
    metrics = TurnMetrics(
        interface="api_stream",
        chat_id=request.chat_id,
        primary_model=settings.describe_model(),
    )
    config = {"configurable": {"thread_id": thread_id}, "callbacks": [metrics]}

    async def events():
        yield f"data: {json.dumps({'thread_id': thread_id})}\n\n"
        try:
            async with asyncio.timeout(settings.turn_timeout_seconds):
                async for chunk, _meta in app.state.agent.astream(
                    {"messages": [{"role": "user", "content": request.message}]},
                    config=config,
                    context=AssistantContext(chat_id=request.chat_id),
                    stream_mode="messages",
                ):
                    if isinstance(chunk, AIMessageChunk):
                        metrics.observe_chunk(chunk)
                        text = message_text(chunk)
                        if text:
                            yield f"data: {json.dumps({'delta': text})}\n\n"
        except TimeoutError as exc:
            metrics.finish(success=False, error=exc)
            yield f"data: {json.dumps({'error': 'The request timed out.'})}\n\n"
        except Exception as exc:
            metrics.finish(success=False, error=exc)
            logger.exception("Streaming chat request failed")
            yield f"data: {json.dumps({'error': f'{type(exc).__name__}: {exc}'})}\n\n"
        else:
            metrics.finish(success=True)
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/notifications", dependencies=[Depends(require_token)])
async def notifications(chat_id: str = Query(default="api", max_length=128)) -> dict[str, object]:
    """Pull reminders that became due for this chat (marks them delivered)."""
    due = get_db().take_due_reminders(chat_id)
    return {"reminders": [{"id": r["id"], "text": r["text"], "due_at": r["due_at"]} for r in due]}


def run() -> None:
    import uvicorn

    uvicorn.run(
        "assistant.interfaces.api:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level="info",
    )


if __name__ == "__main__":
    run()

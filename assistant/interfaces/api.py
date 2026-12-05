from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager, suppress

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from ..config import get_settings
from ..context import AssistantContext
from ..db import get_db, init_db
from ..graph import build_graph
from ..messages import message_text
from ..mcp import load_mcp_tools_safe
from ..tools.browser import close_browser_sessions

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    return {
        "status": "ok" if getattr(app.state, "ready", False) else "starting",
        "app": settings.app_name,
        "model": settings.describe_model(),
        "mcp_tools": getattr(app.state, "mcp_tools", 0),
        "mcp_error": getattr(app.state, "mcp_error", None),
    }


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_token)])
async def chat(request: ChatRequest) -> ChatResponse:
    thread_id = request.thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
    try:
        result = await app.state.agent.ainvoke(
            {"messages": [{"role": "user", "content": request.message}]},
            config=config,
            context=AssistantContext(chat_id=request.chat_id),
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"{type(exc).__name__}: {exc}") from exc

    return ChatResponse(reply=message_text(result["messages"][-1]), thread_id=thread_id)


@app.post("/chat/stream", dependencies=[Depends(require_token)])
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    thread_id = request.thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}

    async def events():
        yield f"data: {json.dumps({'thread_id': thread_id})}\n\n"
        try:
            async for chunk, _meta in app.state.agent.astream(
                {"messages": [{"role": "user", "content": request.message}]},
                config=config,
                context=AssistantContext(chat_id=request.chat_id),
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk):
                    text = message_text(chunk)
                    if text:
                        yield f"data: {json.dumps({'delta': text})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'error': f'{type(exc).__name__}: {exc}'})}\n\n"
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

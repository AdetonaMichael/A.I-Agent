"""Offline tests - no API key or network required.

The agent's model is injectable precisely so the wiring (tools, middleware,
checkpointer, context) can be tested without burning free-tier quota.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from assistant.config import Settings
from assistant.context import AssistantContext
from assistant.db import Database
from assistant.graph import build_graph
from assistant.tools.reminders import parse_when


class FakeModel(BaseChatModel):
    """Always replies with the same text."""

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Hello from the fake model."))]
        )


class ScriptedModel(BaseChatModel):
    """Plays back a fixed list of AIMessages, then repeats the last one."""

    responses: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
        message = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


def make_settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        llm_provider="groq",
        llm_model="openai/gpt-oss-120b",
        timezone="UTC",
    )


def test_graph_replies(tmp_path) -> None:
    agent = build_graph(
        settings=make_settings(tmp_path),
        model=FakeModel(),
        checkpointer=InMemorySaver(),
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "hi"}]},
        config={"configurable": {"thread_id": "t1"}},
        context=AssistantContext(chat_id="test"),
    )
    assert "fake model" in result["messages"][-1].content


def test_tool_call_loop_uses_context(tmp_path, monkeypatch) -> None:
    db = Database(tmp_path / "assistant.db")
    monkeypatch.setattr("assistant.tools.notes.get_db", lambda: db)

    model = ScriptedModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "remember", "args": {"key": "home_city", "value": "Lagos"}, "id": "c1"}
                ],
            ),
            AIMessage(content="Saved it."),
        ]
    )
    agent = build_graph(
        settings=make_settings(tmp_path),
        model=model,
        checkpointer=InMemorySaver(),
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": "remember my city is Lagos"}]},
        config={"configurable": {"thread_id": "t2"}},
        context=AssistantContext(chat_id="test"),
    )

    assert result["messages"][-1].content == "Saved it."
    assert db.recall("home_city")[0]["value"] == "Lagos"


def test_zero_argument_tools_have_groq_compatible_input_schemas() -> None:
    from assistant.tools import ALL_TOOLS

    tools = {tool.name: tool for tool in ALL_TOOLS}
    for name in ("current_time", "list_files", "list_reminders", "list_email_contacts"):
        schema = tools[name].tool_call_schema
        assert set(schema.model_fields) == {"request"}
        assert not schema.model_fields["request"].is_required()


def test_reminder_tool_call_accepts_provider_compatibility_argument(
    tmp_path, monkeypatch
) -> None:
    db = Database(tmp_path / "reminders.db")
    db.add_reminder(
        "test",
        "Deploy the assistant",
        datetime(2026, 12, 1, 9, 0, tzinfo=timezone.utc),
    )
    monkeypatch.setattr("assistant.tools.reminders.get_db", lambda: db)
    monkeypatch.setattr(
        "assistant.tools.reminders.get_settings", lambda: make_settings(tmp_path)
    )
    model = ScriptedModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_reminders",
                        "args": {"request": ""},
                        "id": "list-reminders",
                    }
                ],
            ),
            AIMessage(content="The reminder is scheduled for 2026-12-01 at 09:00."),
        ]
    )
    agent = build_graph(
        settings=make_settings(tmp_path),
        model=model,
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "list my reminders"}]},
        config={"configurable": {"thread_id": "reminder-test"}},
        context=AssistantContext(chat_id="test"),
    )

    tool_result = next(message for message in result["messages"] if message.type == "tool")
    assert "2026-12-01 09:00 - Deploy the assistant" in tool_result.content


def test_async_graph_with_sqlite_checkpointer(tmp_path) -> None:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async def run() -> str:
        async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "cp.db")) as saver:
            agent = build_graph(
                settings=make_settings(tmp_path),
                model=FakeModel(),
                checkpointer=saver,
            )
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": "hi"}]},
                config={"configurable": {"thread_id": "async-1"}},
                context=AssistantContext(chat_id="test"),
            )
            return result["messages"][-1].content

    assert "fake model" in asyncio.run(run())


def test_memory_roundtrip(tmp_path) -> None:
    db = Database(tmp_path / "m.db")
    db.remember("work_hours", "09:00-17:00")
    db.remember("work_hours", "10:00-18:00")  # upsert
    assert db.recall("work_hours")[0]["value"] == "10:00-18:00"
    assert db.forget("work_hours") is True
    assert db.forget("work_hours") is False


def test_reminder_lifecycle(tmp_path) -> None:
    db = Database(tmp_path / "r.db")
    due = datetime.now(timezone.utc) - timedelta(minutes=1)
    future = datetime.now(timezone.utc) + timedelta(hours=1)
    db.add_reminder("cli", "past", due)
    db.add_reminder("cli", "future", future)

    pending = db.due_reminders()
    assert [r["text"] for r in pending] == ["past"]

    taken = db.take_due_reminders("cli")
    assert [r["text"] for r in taken] == ["past"]
    assert db.due_reminders() == []


def test_parse_when_relative() -> None:
    now = datetime(2026, 11, 27, 12, 0, tzinfo=timezone.utc)
    assert parse_when("in 30 minutes", now=now) == now + timedelta(minutes=30)
    assert parse_when("in 2 hours", now=now) == now + timedelta(hours=2)


def test_parse_when_absolute(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "assistant.tools.reminders.get_settings", lambda: make_settings(tmp_path)
    )
    assert parse_when("2026-12-01T09:00") == datetime(
        2026, 12, 1, 9, 0, tzinfo=timezone.utc
    )


def test_parse_when_rejects_garbage() -> None:
    with pytest.raises(ValueError):
        parse_when("whenever you feel like it")


def test_workspace_sandbox(tmp_path, monkeypatch) -> None:
    from assistant.tools import files

    monkeypatch.setattr(files, "get_settings", lambda: make_settings(tmp_path))
    assert "Wrote" in files.write_file.invoke({"path": "notes/a.txt", "content": "hi"})
    assert files.read_file.invoke({"path": "notes/a.txt"}) == "hi"
    assert "escapes" in files.read_file.invoke({"path": "../../etc/passwd"})


def test_http_api(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    import assistant.interfaces.api as api

    class StubAgent:
        async def ainvoke(self, payload, config=None, context=None):  # noqa: ANN001
            return {"messages": [AIMessage(content="pong")]}

    api.settings.data_dir = tmp_path
    api.settings.api_token = None
    monkeypatch.setattr(api, "build_graph", lambda **kwargs: StubAgent())

    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/chat", json={"message": "ping"})
        assert response.status_code == 200
        assert response.json()["reply"] == "pong"


def test_http_api_auth(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    import assistant.interfaces.api as api

    class StubAgent:
        async def ainvoke(self, payload, config=None, context=None):  # noqa: ANN001
            return {"messages": [AIMessage(content="pong")]}

    api.settings.data_dir = tmp_path
    api.settings.api_token = "secret"
    monkeypatch.setattr(api, "build_graph", lambda **kwargs: StubAgent())

    with TestClient(api.app) as client:
        assert client.post("/chat", json={"message": "ping"}).status_code == 401
        ok = client.post(
            "/chat",
            json={"message": "ping"},
            headers={"Authorization": "Bearer secret"},
        )
        assert ok.status_code == 200
        assert ok.json()["reply"] == "pong"

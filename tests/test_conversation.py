from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessageChunk

from assistant.conversation import ConversationManager
from assistant.db import Database


class FakeAgent:
    def __init__(self) -> None:
        self.calls = []

    def stream(self, _input, **kwargs):  # noqa: ANN001, ANN003
        self.calls.append(kwargs)
        yield AIMessageChunk(content="Original "), {}
        yield AIMessageChunk(content="response."), {}

    async def astream(self, _input, **kwargs):  # noqa: ANN001, ANN003
        self.calls.append(kwargs)
        yield AIMessageChunk(content="Async "), {}
        yield AIMessageChunk(content="response."), {}


def test_conversation_manager_streams_and_preserves_original_response() -> None:
    agent = FakeAgent()
    manager = ConversationManager(agent, thread_id="shared", chat_id="cli")

    assert "".join(manager.stream("question")) == "Original response."
    assert manager.last_response == "Original response."
    assert manager.completed is True
    assert agent.calls[0]["config"]["configurable"]["thread_id"] == "shared"
    assert agent.calls[0]["context"].chat_id == "cli"


def test_async_conversation_manager_streams_the_same_contract() -> None:
    agent = FakeAgent()
    manager = ConversationManager(agent, thread_id="telegram", chat_id="tg:42")

    async def collect() -> str:
        return "".join([chunk async for chunk in manager.astream("voice transcript")])

    assert asyncio.run(collect()) == "Async response."
    assert manager.last_response == "Async response."
    assert manager.completed is True
    assert agent.calls[0]["config"]["configurable"]["thread_id"] == "telegram"


def test_local_text_and_voice_can_reuse_a_persisted_thread(tmp_path) -> None:
    db = Database(tmp_path / "assistant.db")

    first = db.get_conversation_thread("local-cli")
    assert db.get_conversation_thread("local-cli") == first
    assert db.get_conversation_thread("local-cli", reset=True) != first
    assert Database(tmp_path / "assistant.db").get_conversation_thread("local-cli") != first

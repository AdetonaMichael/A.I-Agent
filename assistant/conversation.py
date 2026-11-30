from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import Any

from langchain_core.messages import AIMessageChunk

from .context import AssistantContext
from .messages import message_text


class ConversationManager:
    """Stream one turn through the shared agent and preserve its original response."""

    def __init__(self, agent: Any, *, thread_id: str, chat_id: str) -> None:
        self._agent = agent
        self._thread_id = thread_id
        self._chat_id = chat_id
        self.last_response = ""
        self.completed = False

    def stream(self, user_text: str) -> Iterator[str]:
        self.last_response = ""
        self.completed = False
        parts: list[str] = []
        try:
            for chunk, _ in self._agent.stream(
                {"messages": [{"role": "user", "content": user_text}]},
                config={"configurable": {"thread_id": self._thread_id}},
                context=AssistantContext(chat_id=self._chat_id),
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk):
                    text = message_text(chunk)
                    if text:
                        parts.append(text)
                        yield text
            self.completed = True
        finally:
            self.last_response = "".join(parts)

    async def astream(self, user_text: str) -> AsyncIterator[str]:
        self.last_response = ""
        self.completed = False
        parts: list[str] = []
        try:
            async for chunk, _ in self._agent.astream(
                {"messages": [{"role": "user", "content": user_text}]},
                config={"configurable": {"thread_id": self._thread_id}},
                context=AssistantContext(chat_id=self._chat_id),
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk):
                    text = message_text(chunk)
                    if text:
                        parts.append(text)
                        yield text
            self.completed = True
        finally:
            self.last_response = "".join(parts)

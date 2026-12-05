from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import nullcontext
from typing import Any

from langchain_core.messages import AIMessageChunk

from .context import AssistantContext
from .messages import message_text
from .metrics import TurnMetrics


class ConversationManager:
    """Stream one turn through the shared agent and preserve its original response."""

    def __init__(
        self,
        agent: Any,
        *,
        thread_id: str,
        chat_id: str,
        interface: str = "chat",
        primary_model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._agent = agent
        self._thread_id = thread_id
        self._chat_id = chat_id
        self._interface = interface
        self._primary_model = primary_model
        self._timeout_seconds = timeout_seconds
        self.last_response = ""
        self.completed = False

    def _config(self, metrics: TurnMetrics) -> dict[str, Any]:
        return {
            "configurable": {"thread_id": self._thread_id},
            "callbacks": [metrics],
        }

    def stream(self, user_text: str) -> Iterator[str]:
        self.last_response = ""
        self.completed = False
        parts: list[str] = []
        metrics = TurnMetrics(
            interface=self._interface,
            chat_id=self._chat_id,
            primary_model=self._primary_model,
        )
        try:
            for chunk, _ in self._agent.stream(
                {"messages": [{"role": "user", "content": user_text}]},
                config=self._config(metrics),
                context=AssistantContext(chat_id=self._chat_id),
                stream_mode="messages",
            ):
                if isinstance(chunk, AIMessageChunk):
                    metrics.observe_chunk(chunk)
                    text = message_text(chunk)
                    if text:
                        parts.append(text)
                        yield text
            self.completed = True
        except BaseException as exc:
            metrics.finish(success=False, error=exc)
            raise
        else:
            metrics.finish(success=True)
        finally:
            self.last_response = "".join(parts)

    async def astream(self, user_text: str) -> AsyncIterator[str]:
        self.last_response = ""
        self.completed = False
        parts: list[str] = []
        metrics = TurnMetrics(
            interface=self._interface,
            chat_id=self._chat_id,
            primary_model=self._primary_model,
        )
        timeout = (
            asyncio.timeout(self._timeout_seconds)
            if self._timeout_seconds
            else nullcontext()
        )
        try:
            async with timeout:
                async for chunk, _ in self._agent.astream(
                    {"messages": [{"role": "user", "content": user_text}]},
                    config=self._config(metrics),
                    context=AssistantContext(chat_id=self._chat_id),
                    stream_mode="messages",
                ):
                    if isinstance(chunk, AIMessageChunk):
                        metrics.observe_chunk(chunk)
                        text = message_text(chunk)
                        if text:
                            parts.append(text)
                            yield text
            self.completed = True
        except BaseException as exc:
            metrics.finish(success=False, error=exc)
            raise
        else:
            metrics.finish(success=True)
        finally:
            self.last_response = "".join(parts)

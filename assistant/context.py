from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AssistantContext:
    """Per-conversation data available to tools via `ToolRuntime.context`."""

    chat_id: str = "default"

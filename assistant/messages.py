from __future__ import annotations

from typing import Any

from langchain_core.messages import BaseMessage


def message_text(message: BaseMessage | Any) -> str:
    """Extract plain text from a message whose content may be str or blocks."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") in {"text", "text_delta"} and block.get("text"):
                    parts.append(str(block["text"]))
        return "".join(parts)
    return str(content or "")

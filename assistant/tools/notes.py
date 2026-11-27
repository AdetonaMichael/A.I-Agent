from __future__ import annotations

from langchain.tools import tool

from ..db import get_db


@tool
def remember(key: str, value: str) -> str:
    """Save a durable fact or preference in long-term memory.

    Use a short, stable key (e.g. "home_city", "work_hours", "preferred_language")
    so it can be found and updated later. Memories survive restarts.

    Args:
        key: Short unique label, e.g. "home_city".
        value: The fact to store, e.g. "Lagos, Nigeria".
    """
    get_db().remember(key, value)
    return f"Saved memory '{key}'."


@tool
def recall(query: str = "") -> str:
    """Look up saved long-term memories. Pass an empty string to list recent ones.

    Args:
        query: Text to search for in keys and values. Empty lists the most
            recently updated memories.
    """
    rows = get_db().recall(query or None)
    if not rows:
        return "No matching memories." if query else "No memories saved yet."
    lines = [f"- {r['key']}: {r['value']} (updated {r['updated_at']})" for r in rows]
    return "\n".join(lines)


@tool
def forget(key: str) -> str:
    """Delete a saved memory by its exact key.

    Args:
        key: The key used when the memory was saved.
    """
    return f"Deleted memory '{key}'." if get_db().forget(key) else f"No memory named '{key}'."

from __future__ import annotations

from pathlib import Path

from langchain.tools import tool

from ..config import get_settings


def _safe_path(name: str) -> Path:
    root = get_settings().workspace.resolve()
    candidate = (root / name).resolve()
    if candidate != root and not candidate.is_relative_to(root):
        raise ValueError(f"Path {name!r} escapes the workspace.")
    return candidate


@tool
def list_files(request: str = "") -> str:
    """List files in the assistant's scratch workspace.

    Args:
        request: Compatibility field; leave empty.
    """
    root = get_settings().workspace.resolve()
    root.mkdir(parents=True, exist_ok=True)
    entries = sorted(p for p in root.rglob("*") if p.is_file())
    if not entries:
        return "Workspace is empty."
    lines = []
    for path in entries[:200]:
        rel = path.relative_to(root)
        lines.append(f"- {rel} ({path.stat().st_size} bytes)")
    return "\n".join(lines)


@tool
def read_file(path: str) -> str:
    """Read a UTF-8 text file from the scratch workspace.

    Args:
        path: Path relative to the workspace, e.g. "notes/todo.md".
    """
    try:
        target = _safe_path(path)
    except ValueError as exc:
        return str(exc)
    if not target.is_file():
        return f"No such file: {path}"
    if target.stat().st_size > 1_000_000:
        return f"File too large to read ({target.stat().st_size} bytes)."
    return target.read_text(encoding="utf-8", errors="replace")


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a UTF-8 text file in the scratch workspace.

    Args:
        path: Path relative to the workspace, e.g. "notes/todo.md".
        content: Full file content to write.
    """
    try:
        target = _safe_path(path)
    except ValueError as exc:
        return str(exc)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Wrote {len(content)} characters to {path}."

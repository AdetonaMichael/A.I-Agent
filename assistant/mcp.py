from __future__ import annotations

import logging

from langchain_core.tools import BaseTool

from .config import Settings

logger = logging.getLogger(__name__)


async def load_mcp_tools(settings: Settings) -> list[BaseTool]:
    """Discover tools from the configured Acceding Titans MCP server."""
    url = settings.acceding_titans_mcp_url
    token = settings.acceding_titans_mcp_token

    if not url:
        return []
    if token is None:
        raise ValueError(
            "ACCEEDING_TITANS_MCP_TOKEN is required when "
            "ACCEEDING_TITANS_MCP_URL is configured."
        )

    try:
        from fastmcp import Client
        from langchain.mcp import MCPAdapter
    except ImportError as exc:
        raise RuntimeError(
            "MCP support is missing. Install the project dependencies with "
            "'python -m pip install -r requirements.txt'."
        ) from exc

    client = Client(url, auth=token.get_secret_value())
    async with MCPAdapter(client) as adapter:
        tools = await adapter.list_tools()

    if not tools:
        raise RuntimeError(
            f"The MCP server at {url} connected but did not advertise any tools."
        )

    return tools


async def load_mcp_tools_safe(settings: Settings) -> tuple[list[BaseTool], str | None]:
    """Load MCP tools without letting an outage stop the assistant.

    Returns the tools plus an error string when discovery failed. Callers can
    log/expose the error and keep serving requests with the remaining tools.
    """
    try:
        return await load_mcp_tools(settings), None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.warning("Acceding Titans MCP tools unavailable: %s", error)
        return [], error

from __future__ import annotations

import asyncio

import pytest
from langchain_core.tools import StructuredTool
from pydantic import SecretStr, ValidationError

from assistant.config import Settings
from assistant.mcp import load_mcp_tools, load_mcp_tools_safe


def test_mcp_connection_is_optional_and_requires_url_and_token() -> None:
    settings = Settings(_env_file=None)
    assert asyncio.run(load_mcp_tools(settings)) == []

    with pytest.raises(ValidationError, match="Set both"):
        Settings(
            _env_file=None,
            acceding_titans_mcp_url="https://example.test/mcp/acceding-titans",
        )

    with pytest.raises(ValidationError, match="Set both"):
        Settings(_env_file=None, acceding_titans_mcp_token="secret")


@pytest.mark.parametrize(
    "url",
    [
        "http://example.test/mcp/acceding-titans",
        "https://example.test/not-mcp",
        "https://user:password@example.test/mcp/acceding-titans",
        "https://example.test/mcp/acceding-titans?token=secret",
    ],
)
def test_mcp_configuration_rejects_insecure_or_wrong_endpoints(url: str) -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            acceding_titans_mcp_url=url,
            acceding_titans_mcp_token=SecretStr("test-token"),
        )


def test_mcp_loader_discovers_tools_and_uses_configured_bearer_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastmcp import Client
    from langchain.mcp import MCPAdapter

    tool = StructuredTool.from_function(
        lambda: "Connected",
        name="get-my-account-overview",
        description="Read the authenticated member account.",
    )
    calls: dict[str, object] = {}

    class FakeClient:
        def __init__(self, url: str, auth: str) -> None:
            calls["url"] = url
            calls["auth"] = auth

    class FakeAdapter:
        def __init__(self, client: FakeClient) -> None:
            calls["client"] = client

        async def __aenter__(self) -> FakeAdapter:
            return self

        async def __aexit__(self, *_args: object) -> None:
            calls["closed"] = True

        async def list_tools(self) -> list[StructuredTool]:
            return [tool]

    monkeypatch.setattr("fastmcp.Client", FakeClient)
    monkeypatch.setattr("langchain.mcp.MCPAdapter", FakeAdapter)
    settings = Settings(
        _env_file=None,
        acceding_titans_mcp_url="https://example.test/mcp/acceding-titans",
        acceding_titans_mcp_token="test-token",
    )

    tools = asyncio.run(load_mcp_tools(settings))

    assert [item.name for item in tools] == ["get-my-account-overview"]
    assert calls["url"] == settings.acceding_titans_mcp_url
    assert calls["auth"] == "test-token"
    assert calls["closed"] is True


def test_mcp_env_variables_bind_despite_documented_typo(monkeypatch) -> None:
    monkeypatch.setenv(
        "ACCEEDING_TITANS_MCP_URL", "https://example.test/mcp/acceding-titans"
    )
    monkeypatch.setenv("ACCEEDING_TITANS_MCP_TOKEN", "test-token")

    settings = Settings(_env_file=None)

    assert (
        settings.acceding_titans_mcp_url
        == "https://example.test/mcp/acceding-titans"
    )
    assert settings.acceding_titans_mcp_token is not None
    assert settings.acceding_titans_mcp_token.get_secret_value() == "test-token"


def test_mcp_env_variables_accept_correct_spelling(monkeypatch) -> None:
    monkeypatch.setenv(
        "ACCEDING_TITANS_MCP_URL", "https://example.test/mcp/acceding-titans"
    )
    monkeypatch.setenv("ACCEDING_TITANS_MCP_TOKEN", "test-token")

    settings = Settings(_env_file=None)

    assert (
        settings.acceding_titans_mcp_url
        == "https://example.test/mcp/acceding-titans"
    )
    assert settings.acceding_titans_mcp_token is not None


def test_safe_loader_returns_no_tools_when_discovery_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def failing_loader(_settings):  # noqa: ANN001
        raise ConnectionError("mcp is down")

    monkeypatch.setattr("assistant.mcp.load_mcp_tools", failing_loader)

    tools, error = asyncio.run(load_mcp_tools_safe(Settings(_env_file=None)))

    assert tools == []
    assert error is not None
    assert "ConnectionError" in error


def test_api_starts_when_mcp_is_unreachable(tmp_path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    import assistant.interfaces.api as api

    class StubAgent:
        async def ainvoke(self, payload, config=None, context=None):  # noqa: ANN001
            return {"messages": []}

    async def failing_loader(_settings):  # noqa: ANN001
        return [], "ConnectionError: mcp is down"

    api.settings.data_dir = tmp_path
    api.settings.api_token = None
    monkeypatch.setattr(api, "load_mcp_tools_safe", failing_loader)
    monkeypatch.setattr(api, "build_graph", lambda **kwargs: StubAgent())

    with TestClient(api.app) as client:
        body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["mcp_tools"] == 0
    assert "ConnectionError" in body["mcp_error"]

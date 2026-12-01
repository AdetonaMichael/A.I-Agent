from __future__ import annotations

import re
import socket
from datetime import timedelta
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from assistant.config import Settings
from assistant.db import Database, utcnow
from assistant.tools import browser as browser_tools


def _runtime(chat_id: str, user_text: str):
    return SimpleNamespace(
        context=SimpleNamespace(chat_id=chat_id),
        state={"messages": [HumanMessage(content=user_text)]},
    )


def test_browser_domain_updates_require_exact_owner_message(tmp_path, monkeypatch) -> None:
    db = Database(tmp_path / "assistant.db")
    settings = Settings(_env_file=None)
    monkeypatch.setattr(browser_tools, "get_db", lambda: db)
    monkeypatch.setattr(browser_tools, "get_settings", lambda: settings)
    manage = browser_tools.browser_manage_domains.func

    rejected = manage("add", "shop.example", _runtime("cli", "please allow shop.example"))
    assert "No domain change made" in rejected
    assert db.list_browser_domains() == []

    added = manage(
        "add",
        "Shop.Example.",
        _runtime("cli", "BROWSER ALLOW shop.example"),
    )
    assert "Added exact host 'shop.example'" in added
    assert db.list_browser_domains() == ["shop.example"]

    removed = manage(
        "remove",
        "shop.example",
        _runtime("cli", "BROWSER REMOVE shop.example"),
    )
    assert "Removed exact host" in removed
    assert db.list_browser_domains() == []


def test_browser_domain_validation_rejects_wildcards_and_urls() -> None:
    for domain in ("*.example.com", "https://example.com", "example.com/path", "example.com:443"):
        with pytest.raises(browser_tools.BrowserToolError):
            browser_tools._normalize_host(domain)

    assert browser_tools._normalize_host("BÜCHER.example") == "xn--bcher-kva.example"


def test_browser_request_guard_requires_allowlist_https_and_public_dns(
    tmp_path,
    monkeypatch,
) -> None:
    settings = Settings(_env_file=None, browser_allowed_domains="shop.example")
    db = Database(tmp_path / "assistant.db")
    monkeypatch.setattr(browser_tools, "get_settings", lambda: settings)
    monkeypatch.setattr(browser_tools, "get_db", lambda: db)

    def public_address(host, *_args, **_kwargs):  # noqa: ANN001, ANN002, ANN003
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))]

    monkeypatch.setattr(browser_tools.socket, "getaddrinfo", public_address)
    controller = browser_tools.BrowserController()
    controller._validate_request("https://shop.example/login")
    controller._validate_request("http://127.0.0.1:8080/")

    with pytest.raises(browser_tools.BrowserToolError, match="not allowed"):
        controller._validate_request("https://other.example/")
    with pytest.raises(browser_tools.BrowserToolError, match="must use HTTPS"):
        controller._validate_request("http://shop.example/")

    def private_address(host, *_args, **_kwargs):  # noqa: ANN001, ANN002, ANN003
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.4", 0))]

    monkeypatch.setattr(browser_tools.socket, "getaddrinfo", private_address)
    with pytest.raises(browser_tools.BrowserToolError, match="private or non-public"):
        controller._validate_request("https://shop.example/")


class FakeLocator:
    def __init__(self) -> None:
        self.clicks = 0
        self.filled: list[str] = []
        self.metadata = {
            "type": "text",
            "name": "full_name",
            "autocomplete": "",
            "tag": "input",
        }

    def count(self) -> int:
        return 1

    def evaluate(self, _script: str) -> dict[str, str]:
        return self.metadata

    def is_visible(self) -> bool:
        return True

    def is_enabled(self) -> bool:
        return True

    def fill(self, value: str) -> None:
        self.filled.append(value)

    def click(self) -> None:
        self.clicks += 1


class FakePage:
    url = "http://localhost:8000/signup"

    def __init__(self) -> None:
        self.button = FakeLocator()
        self.field = FakeLocator()

    def is_closed(self) -> bool:
        return False

    def get_by_label(self, _label: str, *, exact: bool):
        assert exact
        return self.field

    def get_by_placeholder(self, _placeholder: str, *, exact: bool):
        assert exact
        return self.field

    def get_by_role(self, role: str, *, name: str, exact: bool):
        assert role == "button"
        assert name == "Create account"
        assert exact
        return self.button


class FakeLinkLocator:
    def __init__(self, href: str) -> None:
        self.href = href
        self.clicks = 0

    def count(self) -> int:
        return 1

    def get_attribute(self, name: str) -> str:
        assert name == "href"
        return self.href

    def click(self) -> None:
        self.clicks += 1


class FakeLinkPage(FakePage):
    def __init__(self, href: str, name: str = "Run script") -> None:
        super().__init__()
        self.link = FakeLinkLocator(href)
        self.link_name = name

    def get_by_role(self, role: str, *, name: str, exact: bool):
        assert role == "link"
        assert name == self.link_name
        assert exact
        return self.link


class FakeInspectLocator:
    def __init__(self, selector: str) -> None:
        self.selector = selector

    def inner_text(self, *, timeout: int) -> str:
        assert timeout > 0
        return "Sign in"

    def evaluate_all(self, script: str):
        if self.selector == "input, textarea, select, button":
            assert "el.value" not in script
            return [{
                "tag": "input",
                "type": "password",
                "label": "Password",
                "aria": "",
                "placeholder": "",
                "name": "password",
                "text": "",
                "disabled": False,
            }]
        return []


class FakeInspectPage(FakePage):
    url = "http://localhost:8000/login?token=should-not-be-returned"

    def locator(self, selector: str) -> FakeInspectLocator:
        return FakeInspectLocator(selector)

    def title(self) -> str:
        return "Sign in"


def _fake_browser_session(page: FakePage):
    context = SimpleNamespace(pages=[page])
    return SimpleNamespace(context=context, page=page)


def test_browser_fill_never_accepts_password_or_payment_fields(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(browser_tools, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(
        browser_tools,
        "get_db",
        lambda: Database(tmp_path / "assistant.db"),
    )
    controller = browser_tools.BrowserController()
    page = FakePage()
    controller._sessions["cli"] = _fake_browser_session(page)

    with pytest.raises(browser_tools.BrowserToolError, match="entered directly"):
        controller._do_fill("cli", "Password", "secret")
    page.field.metadata["name"] = "credit_card"
    with pytest.raises(browser_tools.BrowserToolError, match="entered directly"):
        controller._do_fill("cli", "full name", "value")
    page.field.metadata.update(type="password", name="login")
    with pytest.raises(browser_tools.BrowserToolError, match="entered directly"):
        controller._do_fill("cli", "full name", "value")


def test_browser_inspection_never_reads_field_values_or_url_query(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(browser_tools, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(
        browser_tools,
        "get_db",
        lambda: Database(tmp_path / "assistant.db"),
    )
    controller = browser_tools.BrowserController()
    page = FakeInspectPage()
    controller._sessions["cli"] = _fake_browser_session(page)

    result = controller._do_inspect("cli")

    assert "should-not-be-returned" not in result
    assert "Password" in result
    assert "values are intentionally not read" in result


def test_browser_rejects_javascript_links_before_clicking(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(browser_tools, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(
        browser_tools,
        "get_db",
        lambda: Database(tmp_path / "assistant.db"),
    )
    controller = browser_tools.BrowserController()
    page = FakeLinkPage("javascript:alert('unsafe')")
    controller._sessions["cli"] = _fake_browser_session(page)

    with pytest.raises(browser_tools.BrowserToolError, match="Only HTTP and HTTPS"):
        controller._do_click("cli", "Run script", "link")
    assert page.link.clicks == 0


@pytest.mark.parametrize("destination_changed", [False, True])
def test_consequential_link_click_requires_separate_confirmation(
    tmp_path,
    monkeypatch,
    destination_changed: bool,
) -> None:
    monkeypatch.setattr(browser_tools, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(
        browser_tools,
        "get_db",
        lambda: Database(tmp_path / "assistant.db"),
    )
    controller = browser_tools.BrowserController()
    page = FakeLinkPage("http://localhost:8000/create", "Create account")
    controller._sessions["cli"] = _fake_browser_session(page)

    prepared = controller._do_click("cli", "Create account", "link")
    code = re.search(r"BROWSER CONFIRM ([A-F0-9]{8})", prepared).group(1)
    assert page.link.clicks == 0

    if destination_changed:
        page.link.href = "http://localhost:8000/changed"
    result = controller._do_confirm_click(
        "cli",
        code,
        f"BROWSER CONFIRM {code}",
        {"localhost", "127.0.0.1", "::1"},
    )

    if destination_changed:
        assert "destination changed" in result
        assert page.link.clicks == 0
    else:
        assert "Activated the user-confirmed link" in result
        assert page.link.clicks == 1


def test_browser_button_click_requires_exact_separate_confirmation(
    tmp_path,
    monkeypatch,
) -> None:
    settings = Settings(_env_file=None)
    db = Database(tmp_path / "assistant.db")
    monkeypatch.setattr(browser_tools, "get_settings", lambda: settings)
    monkeypatch.setattr(browser_tools, "get_db", lambda: db)
    controller = browser_tools.BrowserController()
    page = FakePage()
    controller._sessions["cli"] = _fake_browser_session(page)

    prepared = controller._do_click("cli", "Create account", "button")
    code = re.search(r"BROWSER CONFIRM ([A-F0-9]{8})", prepared).group(1)
    assert page.button.clicks == 0

    wrong_turn = controller._do_confirm_click(
        "cli",
        code,
        "Yes, go ahead",
        {"localhost", "127.0.0.1", "::1"},
    )
    assert "must be exactly" in wrong_turn
    assert page.button.clicks == 0

    confirmed = controller._do_confirm_click(
        "cli",
        code,
        f"BROWSER CONFIRM {code}",
        {"localhost", "127.0.0.1", "::1"},
    )
    assert "user-confirmed button" in confirmed
    assert page.button.clicks == 1

    replay = controller._do_confirm_click(
        "cli",
        code,
        f"BROWSER CONFIRM {code}",
        {"localhost", "127.0.0.1", "::1"},
    )
    assert "No pending" in replay
    assert page.button.clicks == 1


def test_browser_confirmation_expires(tmp_path, monkeypatch) -> None:
    settings = Settings(_env_file=None)
    db = Database(tmp_path / "assistant.db")
    monkeypatch.setattr(browser_tools, "get_settings", lambda: settings)
    monkeypatch.setattr(browser_tools, "get_db", lambda: db)
    controller = browser_tools.BrowserController()
    page = FakePage()
    controller._sessions["cli"] = _fake_browser_session(page)
    controller._do_click("cli", "Create account", "button")
    pending = controller._pending_clicks["cli"]
    controller._pending_clicks["cli"] = browser_tools.PendingClick(
        code_hash=pending.code_hash,
        target=pending.target,
        role=pending.role,
        host=pending.host,
        page_url=pending.page_url,
        expires_at=utcnow() - timedelta(seconds=1),
    )

    result = controller._do_confirm_click(
        "cli",
        "DEADBEEF",
        "BROWSER CONFIRM DEADBEEF",
        {"localhost", "127.0.0.1", "::1"},
    )

    assert "expired" in result
    assert page.button.clicks == 0


def test_browser_tools_are_opt_in_and_playwright_is_optional(tmp_path) -> None:
    from assistant.graph import build_graph
    from assistant.context import AssistantContext
    from tests.test_smoke import FakeModel, make_settings
    from langgraph.checkpoint.memory import InMemorySaver

    class CapturingModel(FakeModel):
        seen_tools: list[str] = []

        def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
            _ = kwargs
            self.seen_tools = [item.name for item in tools]
            return self

    model_off = CapturingModel()
    agent_off = build_graph(
        settings=make_settings(tmp_path),
        model=model_off,
        checkpointer=InMemorySaver(),
    )
    agent_off.invoke(
        {"messages": [{"role": "user", "content": "hello"}]},
        config={"configurable": {"thread_id": "browser-disabled"}},
        context=AssistantContext(chat_id="test"),
    )
    assert not any(name.startswith("browser_") for name in model_off.seen_tools)

    browser_settings = make_settings(tmp_path)
    browser_settings.browser_enabled = True
    model_on = CapturingModel()
    agent_on = build_graph(
        settings=browser_settings,
        model=model_on,
        checkpointer=InMemorySaver(),
    )
    agent_on.invoke(
        {"messages": [{"role": "user", "content": "hello"}]},
        config={"configurable": {"thread_id": "browser-enabled"}},
        context=AssistantContext(chat_id="test"),
    )
    assert {
        "browser_manage_domains",
        "browser_open",
        "browser_inspect",
        "browser_fill",
        "browser_select_option",
        "browser_click",
        "browser_confirm_click",
        "browser_close",
    }.issubset(model_on.seen_tools)


def test_browser_domain_added_by_one_chat_is_global_owner_allowlist(tmp_path) -> None:
    db = Database(tmp_path / "assistant.db")
    assert db.add_browser_domain("docs.example")
    assert db.list_browser_domains() == ["docs.example"]

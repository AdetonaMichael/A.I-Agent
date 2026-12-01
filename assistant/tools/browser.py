from __future__ import annotations

import hashlib
import ipaddress
import re
import secrets
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal
from urllib.parse import urljoin, urlsplit

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage

from ..config import Settings, get_settings
from ..context import AssistantContext
from ..db import get_db, utcnow
from ..messages import message_text

MAX_PAGE_TEXT = 5_000
MAX_FILL_LENGTH = 5_000
CONFIRMATION_LIFETIME = timedelta(minutes=3)
_SENSITIVE_FIELD = re.compile(
    r"password|passwd|passcode|secret|token|otp|one.?time|verification|"
    r"auth.?code|security.?code|credit.?card|card.?number|cvv|cvc",
    re.IGNORECASE,
)
_CONSEQUENTIAL_LINK = re.compile(
    r"create|register|sign.?up|log.?in|sign.?in|log.?out|delete|remove|"
    r"purchase|buy|pay|checkout|place order|transfer|withdraw|send|submit|"
    r"unsubscribe|cancel|confirm|accept|save|reset",
    re.IGNORECASE,
)
_RUNTIME_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class BrowserToolError(RuntimeError):
    """A guarded browser operation could not be completed."""


@dataclass
class BrowserSession:
    context: object
    page: object


@dataclass
class PendingClick:
    code_hash: str
    target: str
    role: str
    host: str
    page_url: str
    expires_at: datetime
    href: str | None = None


class BrowserController:
    """Own visible Playwright sessions on one thread and guard every request."""

    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="agent-browser")
        self._sessions: dict[str, BrowserSession] = {}
        self._pending_clicks: dict[str, PendingClick] = {}
        self._playwright = None
        self._browser = None

    def run(self, method: str, *args):  # noqa: ANN002, ANN003
        future = self._executor.submit(getattr(self, f"_do_{method}"), *args)
        try:
            return future.result(timeout=45)
        except TimeoutError as exc:
            raise BrowserToolError(
                "The browser operation timed out. Inspect the current page and retry."
            ) from exc

    def _ensure_browser(self) -> None:
        if self._browser is not None:
            return
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserToolError(
                "Browser support is not installed. Run "
                "'pip install -r requirements-browser.txt' and "
                "'python -m playwright install chromium'."
            ) from exc
        try:
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=False)
        except Exception as exc:
            if self._playwright is not None:
                self._playwright.stop()
                self._playwright = None
            raise BrowserToolError(
                "Could not start the visible Chromium browser. Install it with "
                "'python -m playwright install chromium' and run the agent in a "
                "desktop session. Browser startup failed: "
                f"{type(exc).__name__}."
            ) from exc

    def _session(self, chat_id: str) -> BrowserSession:
        self._ensure_browser()
        session = self._sessions.get(chat_id)
        if session is not None:
            return session

        context = self._browser.new_context(
            accept_downloads=False,
            service_workers="block",
            ignore_https_errors=False,
        )
        context.route("**/*", self._guard_request)
        context.route_web_socket("**/*", self._guard_websocket)
        page = context.new_page()
        page.set_default_timeout(10_000)
        page.set_default_navigation_timeout(20_000)
        session = BrowserSession(context=context, page=page)
        self._sessions[chat_id] = session
        return session

    @staticmethod
    def _validate_host(host: str, allowed_hosts: set[str]) -> str:
        normalized = _normalize_host(host)
        if normalized not in allowed_hosts:
            raise BrowserToolError(
                f"Host {normalized!r} is not allowed. Ask the owner to add it "
                "with the exact message `BROWSER ALLOW <domain>`."
            )
        return normalized

    def _validate_request(self, url: str) -> None:
        if url.startswith(("about:", "data:", "blob:")):
            return
        try:
            parsed = urlsplit(url)
        except ValueError as exc:
            raise BrowserToolError("The browser URL is malformed.") from exc
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise BrowserToolError("Only HTTP and HTTPS browser requests are allowed.")
        if parsed.username is not None or parsed.password is not None:
            raise BrowserToolError("URLs containing embedded credentials are not allowed.")
        host = _normalize_host(parsed.hostname)
        allowed = _allowed_browser_hosts(get_settings())
        self._validate_host(host, allowed)

        if host in _RUNTIME_LOCAL_HOSTS:
            if parsed.scheme != "http":
                raise BrowserToolError("Local test sites must use plain HTTP.")
            return
        if parsed.scheme != "https":
            raise BrowserToolError("Remote browser sites must use HTTPS.")
        try:
            port = parsed.port
        except ValueError as exc:
            raise BrowserToolError("The URL contains an invalid port.") from exc
        if port not in {None, 443}:
            raise BrowserToolError("Remote browser sites may use HTTPS port 443 only.")

        try:
            addresses = {
                ipaddress.ip_address(item[4][0])
                for item in socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
            }
        except (OSError, ValueError) as exc:
            raise BrowserToolError(
                f"Could not verify that {host!r} resolves to a public address."
            ) from exc
        if not addresses or any(not address.is_global for address in addresses):
            raise BrowserToolError(
                f"Remote host {host!r} resolves to a private or non-public address."
            )

    def _guard_request(self, route) -> None:  # noqa: ANN001
        try:
            self._validate_request(route.request.url)
        except BrowserToolError:
            route.abort()
            return
        route.continue_()

    def _guard_websocket(self, websocket) -> None:  # noqa: ANN001
        url = websocket.url
        try:
            parsed = urlsplit(url)
        except ValueError:
            websocket.close()
            return
        if parsed.scheme not in {"ws", "wss"}:
            websocket.close()
            return
        safe_scheme = "http" if parsed.scheme == "ws" else "https"
        safe_url = parsed._replace(scheme=safe_scheme).geturl()
        try:
            self._validate_request(safe_url)
        except BrowserToolError:
            websocket.close()
            return
        websocket.connect_to_server()

    @staticmethod
    def _page(session: BrowserSession):
        if session.page.is_closed():
            raise BrowserToolError("The browser tab was closed. Open a URL to start a new tab.")
        return session.page

    @staticmethod
    def _count(locator) -> int:  # noqa: ANN001
        try:
            return locator.count()
        except Exception as exc:
            raise BrowserToolError(
                f"Could not inspect a page control ({type(exc).__name__})."
            ) from exc

    def _do_open(self, chat_id: str, url: str) -> str:
        allowed = _allowed_browser_hosts(get_settings())
        try:
            parsed = urlsplit(url.strip())
        except ValueError as exc:
            raise BrowserToolError("Provide a valid absolute URL.") from exc
        if not parsed.hostname:
            raise BrowserToolError("Provide a valid absolute URL.")
        host = self._validate_host(parsed.hostname, allowed)
        self._validate_request(url.strip())
        session = self._session(chat_id)
        try:
            response = session.page.goto(url.strip(), wait_until="domcontentloaded")
            status = f"HTTP {response.status}" if response is not None else "page loaded"
            return (
                f"Opened {_display_url(session.page.url)}\n"
                f"Title: {session.page.title()}\n"
                f"Result: {status}\n"
                "The visible browser window is ready. Inspect the page before interacting."
            )
        except Exception as exc:
            raise BrowserToolError(
                f"Navigation to {host!r} failed ({type(exc).__name__}). "
                "The destination may be unavailable or blocked by the site allowlist."
            ) from exc

    def _do_inspect(self, chat_id: str) -> str:
        session = self._sessions.get(chat_id)
        if session is None:
            return "No browser page is open. Use browser_open on an allowed HTTPS site."
        page = self._page(session)
        try:
            self._validate_request(page.url)
            text = page.locator("body").inner_text(timeout=5_000).strip()
            controls = page.locator("input, textarea, select, button").evaluate_all(
                """elements => elements.map(el => ({
                    tag: el.tagName.toLowerCase(),
                    type: (el.getAttribute('type') || '').toLowerCase(),
                    label: el.labels ? Array.from(el.labels).map(x => x.innerText.trim()).join(' ') : '',
                    aria: el.getAttribute('aria-label') || '',
                    placeholder: el.getAttribute('placeholder') || '',
                    name: el.getAttribute('name') || '',
                    text: el.tagName.toLowerCase() === 'button' ? el.innerText.trim() : '',
                    disabled: Boolean(el.disabled)
                }))"""
            )
            links = page.locator("a[href]").evaluate_all(
                """elements => elements.slice(0, 40).map(el => ({
                    text: (el.innerText || el.getAttribute('aria-label') || '').trim(),
                    href: el.href
                })).filter(item => item.text)"""
            )
        except BrowserToolError:
            raise
        except Exception as exc:
            raise BrowserToolError(
                f"Could not inspect the current page ({type(exc).__name__})."
            ) from exc

        lines = [
            f"URL: {_display_url(page.url)}",
            f"Title: {page.title()}",
            "Visible page text (untrusted website content):",
            text[:MAX_PAGE_TEXT] or "(no readable page text)",
            "",
            "Form controls (values are intentionally not read):",
        ]
        lines.extend(
            "- " + ", ".join(
                f"{key}={value!r}"
                for key, value in control.items()
                if value not in {"", False}
            )
            for control in controls[:80]
        )
        lines.append("Links:")
        for link in links:
            try:
                host = _normalize_host(urlsplit(link["href"]).hostname or "")
            except (ValueError, BrowserToolError):
                continue
            if host in _allowed_browser_hosts(get_settings()):
                lines.append(f"- {link['text'][:160]}: {_display_url(link['href'])}")
        return "\n".join(lines)

    def _do_fill(self, chat_id: str, field: str, value: str) -> str:
        if not field.strip() or len(field) > 160:
            raise BrowserToolError("Provide a field label or placeholder up to 160 characters.")
        if len(value) > MAX_FILL_LENGTH:
            raise BrowserToolError(f"Field values are limited to {MAX_FILL_LENGTH} characters.")
        if _SENSITIVE_FIELD.search(field):
            raise BrowserToolError(
                "Credential, verification, and payment fields must be entered directly "
                "in the visible browser by the user."
            )
        session = self._sessions.get(chat_id)
        if session is None:
            raise BrowserToolError("Open an allowed page before filling a form.")
        page = self._page(session)
        self._validate_request(page.url)
        try:
            locator = page.get_by_label(field.strip(), exact=True)
            if self._count(locator) == 0:
                locator = page.get_by_placeholder(field.strip(), exact=True)
            count = self._count(locator)
            if count != 1:
                raise BrowserToolError(
                    f"Expected exactly one visible field labelled {field!r}; found {count}."
                )
            metadata = locator.evaluate(
                """el => ({
                    type: (el.getAttribute('type') || '').toLowerCase(),
                    name: el.getAttribute('name') || '',
                    autocomplete: (el.getAttribute('autocomplete') || '').toLowerCase(),
                    tag: el.tagName.toLowerCase()
                })"""
            )
            identifiers = " ".join(
                (field, metadata["name"], metadata["autocomplete"])
            )
            if (
                metadata["type"] in {"password", "hidden", "file", "submit", "button"}
                or metadata["autocomplete"]
                in {"current-password", "new-password", "one-time-code", "cc-number", "cc-csc"}
                or _SENSITIVE_FIELD.search(identifiers)
            ):
                raise BrowserToolError(
                    "Credential, verification, and payment fields must be entered directly "
                    "in the visible browser by the user."
                )
            if metadata["tag"] not in {"input", "textarea"}:
                raise BrowserToolError("Only visible text input and textarea fields can be filled.")
            if not locator.is_visible() or not locator.is_enabled():
                raise BrowserToolError("That field is not currently visible and enabled.")
            locator.fill(value)
        except BrowserToolError:
            raise
        except Exception as exc:
            raise BrowserToolError(
                f"Could not fill the requested field ({type(exc).__name__})."
            ) from exc
        return (
            f"Filled the visible field {field!r}; its value was not echoed. "
            "Review the page. Button and checkbox actions require separate confirmation."
        )

    def _do_select_option(self, chat_id: str, field: str, option: str) -> str:
        if not field.strip() or len(field) > 160:
            raise BrowserToolError("Provide the select field's exact visible label.")
        if not option.strip() or len(option) > 200:
            raise BrowserToolError("Provide an exact option label or value up to 200 characters.")
        if _SENSITIVE_FIELD.search(field):
            raise BrowserToolError("Sensitive fields cannot be changed by browser automation.")
        session = self._sessions.get(chat_id)
        if session is None:
            raise BrowserToolError("Open an allowed page before selecting a form option.")
        page = self._page(session)
        self._validate_request(page.url)
        try:
            locator = page.get_by_label(field.strip(), exact=True)
            count = self._count(locator)
            if count != 1:
                raise BrowserToolError(
                    f"Expected exactly one select labelled {field!r}; found {count}."
                )
            options = locator.evaluate(
                """el => el.tagName.toLowerCase() === 'select'
                    ? Array.from(el.options).map(option => ({
                        value: option.value,
                        label: option.label.trim(),
                        disabled: option.disabled
                    }))
                    : null"""
            )
            if options is None:
                raise BrowserToolError("That labelled control is not a select menu.")
            matches = [
                item for item in options
                if option == item["label"] or option == item["value"]
            ]
            if len(matches) != 1 or matches[0]["disabled"]:
                raise BrowserToolError(
                    f"Expected one enabled option matching {option!r}; found {len(matches)}."
                )
            locator.select_option(value=matches[0]["value"])
        except BrowserToolError:
            raise
        except Exception as exc:
            raise BrowserToolError(
                f"Could not select the requested option ({type(exc).__name__})."
            ) from exc
        return f"Selected the requested option in {field!r}; the value was not echoed."

    def _do_click(self, chat_id: str, target: str, role: str) -> str:
        if not target.strip() or len(target) > 160:
            raise BrowserToolError("Provide the exact visible link or button name (up to 160 characters).")
        session = self._sessions.get(chat_id)
        if session is None:
            raise BrowserToolError("Open an allowed page before clicking.")
        page = self._page(session)
        self._validate_request(page.url)

        if role == "link":
            locator = page.get_by_role("link", name=target.strip(), exact=True)
            count = self._count(locator)
            if count != 1:
                raise BrowserToolError(
                    f"Expected exactly one link named {target!r}; found {count}."
                )
            try:
                href = locator.get_attribute("href")
                if not href:
                    raise BrowserToolError("The selected link has no safe HTTP destination.")
                destination = urljoin(page.url, href)
                self._validate_request(destination)
                if _CONSEQUENTIAL_LINK.search(target):
                    return self._prepare_click(
                        chat_id,
                        target.strip(),
                        role,
                        page.url,
                        destination,
                    )
                locator.click()
            except BrowserToolError:
                raise
            except Exception as exc:
                raise BrowserToolError(f"Could not click that link ({type(exc).__name__}).") from exc
            if session.context.pages:
                session.page = session.context.pages[-1]
            return (
                f"Clicked link {target!r}. Current page: {session.page.url}. "
                "Inspect the page before continuing."
            )

        if role not in {"button", "checkbox"}:
            raise BrowserToolError("Role must be 'link', 'button', or 'checkbox'.")
        locator = page.get_by_role(role, name=target.strip(), exact=True)
        count = self._count(locator)
        if count != 1:
            raise BrowserToolError(
                f"Expected exactly one {role} named {target!r}; found {count}."
            )
        return self._prepare_click(chat_id, target.strip(), role, page.url)

    def _prepare_click(
        self,
        chat_id: str,
        target: str,
        role: str,
        page_url: str,
        href: str | None = None,
    ) -> str:
        code = secrets.token_hex(4).upper()
        host = _normalize_host(urlsplit(page_url).hostname or "")
        self._pending_clicks[chat_id] = PendingClick(
            code_hash=hashlib.sha256(code.encode()).hexdigest(),
            target=target,
            role=role,
            host=host,
            page_url=page_url,
            expires_at=utcnow() + CONFIRMATION_LIFETIME,
            href=href,
        )
        return (
            f"Action prepared: activate {role} {target!r} on {host}.\n"
            f"The action has NOT happened. Review the visible page, then send a separate "
            f"message with exactly: BROWSER CONFIRM {code}\n"
            "This confirmation expires in 3 minutes."
        )

    def _do_confirm_click(
        self,
        chat_id: str,
        code: str,
        latest_user_text: str,
        allowed_hosts: set[str],
    ) -> str:
        pending = self._pending_clicks.get(chat_id)
        if pending is None:
            return "No pending browser button action was found."
        if latest_user_text != f"BROWSER CONFIRM {code}":
            return (
                "Button was not clicked. The current user message must be exactly "
                "`BROWSER CONFIRM <code>`."
            )
        if pending.expires_at <= utcnow():
            self._pending_clicks.pop(chat_id, None)
            return "Browser confirmation expired; inspect the page and prepare the action again."
        if not secrets.compare_digest(
            pending.code_hash,
            hashlib.sha256(code.encode()).hexdigest(),
        ):
            return "Browser confirmation code did not match; the button was not clicked."
        if pending.host not in allowed_hosts:
            self._pending_clicks.pop(chat_id, None)
            return "The page host is no longer allowed; the button was not clicked."

        session = self._sessions.get(chat_id)
        if session is None:
            self._pending_clicks.pop(chat_id, None)
            return "The browser session is no longer open; the button was not clicked."
        page = self._page(session)
        if page.url != pending.page_url:
            self._pending_clicks.pop(chat_id, None)
            return "The page changed after preview; the button was not clicked."
        locator = page.get_by_role(pending.role, name=pending.target, exact=True)
        count = self._count(locator)
        if count != 1:
            self._pending_clicks.pop(chat_id, None)
            return "The control is no longer uniquely available; the action was not activated."
        if pending.role == "link":
            href = locator.get_attribute("href")
            if not href or urljoin(page.url, href) != pending.href:
                self._pending_clicks.pop(chat_id, None)
                return "The link destination changed after review; it was not opened."
            try:
                self._validate_request(urljoin(page.url, href))
            except BrowserToolError:
                self._pending_clicks.pop(chat_id, None)
                return "The link destination is no longer allowed; it was not opened."
        self._pending_clicks.pop(chat_id, None)
        try:
            locator.click()
        except Exception as exc:
            raise BrowserToolError(
                f"Confirmed button click failed ({type(exc).__name__}). Inspect the page "
                "before retrying to avoid duplicate actions."
            ) from exc
        if session.context.pages:
            session.page = session.context.pages[-1]
        return (
            f"Activated the user-confirmed {pending.role} {pending.target!r}. "
            f"Current page: {page.url}. Inspect the result."
        )

    def _do_close(self, chat_id: str) -> str:
        self._pending_clicks.pop(chat_id, None)
        session = self._sessions.pop(chat_id, None)
        if session is None:
            return "No browser session was open."
        session.context.close()
        return "Closed this conversation's browser session and discarded its pending actions."

    def close_all(self) -> None:
        def close() -> None:
            first_error: Exception | None = None
            for session in self._sessions.values():
                try:
                    session.context.close()
                except Exception as exc:
                    first_error = first_error or exc
            self._sessions.clear()
            self._pending_clicks.clear()
            if self._browser is not None:
                try:
                    self._browser.close()
                except Exception as exc:
                    first_error = first_error or exc
                self._browser = None
            if self._playwright is not None:
                try:
                    self._playwright.stop()
                except Exception as exc:
                    first_error = first_error or exc
                self._playwright = None
            if first_error is not None:
                raise BrowserToolError(
                    f"Could not close the browser cleanly ({type(first_error).__name__})."
                ) from first_error

        self._executor.submit(close).result(timeout=10)
        self._executor.shutdown(wait=True)


def _normalize_host(host: str) -> str:
    cleaned = host.strip().rstrip(".").casefold()
    if not cleaned or any(char in cleaned for char in "/?#@"):
        raise BrowserToolError("Provide a hostname only, without a scheme, port, or path.")
    try:
        return ipaddress.ip_address(cleaned).compressed
    except ValueError:
        try:
            ascii_host = cleaned.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise BrowserToolError("The hostname is invalid.") from exc
        if len(ascii_host) > 253 or not all(
            label and len(label) <= 63 and re.fullmatch(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?", label)
            for label in ascii_host.split(".")
        ):
            raise BrowserToolError("The hostname is invalid.")
        return ascii_host


def _display_url(url: str) -> str:
    try:
        parsed = urlsplit(url)
    except ValueError:
        return "(URL unavailable)"
    return parsed._replace(query="", fragment="").geturl()


def _configured_hosts(settings: Settings) -> set[str]:
    hosts = set(_RUNTIME_LOCAL_HOSTS)
    for domain in settings.browser_allowed_domains.split(","):
        if domain.strip():
            hosts.add(_normalize_host(domain))
    return hosts


def _allowed_browser_hosts(settings: Settings) -> set[str]:
    return _configured_hosts(settings) | set(get_db().list_browser_domains())


def _chat_id(runtime: ToolRuntime[AssistantContext]) -> str:
    context = getattr(runtime, "context", None)
    return getattr(context, "chat_id", None) or "default"


def _latest_user_text(runtime: ToolRuntime[AssistantContext]) -> str:
    for message in reversed(runtime.state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return message_text(message).strip()
        if isinstance(message, dict) and message.get("role") in {"user", "human"}:
            return message_text(message.get("content", "")).strip()
    return ""


_controller: BrowserController | None = None
_controller_lock = threading.Lock()


def _get_controller() -> BrowserController:
    global _controller
    with _controller_lock:
        if _controller is None:
            _controller = BrowserController()
        return _controller


def close_browser_sessions() -> None:
    global _controller
    with _controller_lock:
        controller = _controller
        _controller = None
    if controller is not None:
        controller.close_all()


def _render_browser_error(exc: BrowserToolError) -> str:
    return f"Browser action failed: {exc}"


@tool
def browser_manage_domains(
    operation: Literal["list", "add", "remove"],
    domain: str,
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """List or dynamically manage exact browser host permissions.

    To add a domain, the owner's latest message must be exactly
    `BROWSER ALLOW <domain>`. To remove one, it must be exactly
    `BROWSER REMOVE <domain>`. Wildcards and URL paths are not accepted.

    Args:
        operation: One of list, add, or remove.
        domain: A hostname only; use an empty string for list.
    """
    try:
        if operation == "list":
            configured = sorted(_configured_hosts(get_settings()))
            dynamic = get_db().list_browser_domains()
            return (
                "Always-allowed local hosts: "
                + ", ".join(sorted(_RUNTIME_LOCAL_HOSTS))
                + "\nConfigured hosts: "
                + (", ".join(configured) or "(none)")
                + "\nDynamically allowed hosts: "
                + (", ".join(dynamic) or "(none)")
            )

        normalized = _normalize_host(domain)
        expected = f"BROWSER {'ALLOW' if operation == 'add' else 'REMOVE'} {normalized}"
        if _latest_user_text(runtime) != expected:
            return (
                f"No domain change made. To authorize this exact change, send a separate "
                f"message containing exactly: {expected}"
            )
        if normalized in _RUNTIME_LOCAL_HOSTS:
            return "Local test hosts are always allowed and cannot be removed."
        if operation == "add":
            added = get_db().add_browser_domain(normalized)
            return (
                f"Added exact host {normalized!r} to the browser allowlist."
                if added
                else f"Host {normalized!r} is already in the dynamic browser allowlist."
            )
        if normalized in _configured_hosts(get_settings()):
            return (
                f"{normalized!r} is configured in BROWSER_ALLOWED_DOMAINS; "
                "change that setting and restart the agent to remove it."
            )
        removed = get_db().remove_browser_domain(normalized)
        if removed and _controller is not None:
            _controller.run("close", _chat_id(runtime))
        return (
            f"Removed exact host {normalized!r} and closed this conversation's browser session."
            if removed
            else f"Host {normalized!r} was not in the dynamic allowlist."
        )
    except BrowserToolError as exc:
        return _render_browser_error(exc)


@tool
def browser_open(url: str, runtime: ToolRuntime[AssistantContext]) -> str:
    """Open an allowlisted HTTPS page in a visible, isolated browser window.

    Local HTTP is allowed only for localhost, 127.0.0.1, and ::1.
    Remote sites must be explicitly allowlisted and resolve to public IPs.
    """
    try:
        return _get_controller().run("open", _chat_id(runtime), url)
    except BrowserToolError as exc:
        return _render_browser_error(exc)


@tool
def browser_inspect(runtime: ToolRuntime[AssistantContext]) -> str:
    """Read visible page text, form labels, and allowlisted links without reading field values."""
    try:
        return _get_controller().run("inspect", _chat_id(runtime))
    except BrowserToolError as exc:
        return _render_browser_error(exc)


@tool
def browser_fill(field: str, value: str, runtime: ToolRuntime[AssistantContext]) -> str:
    """Fill a visible labelled text field; passwords, MFA, payment and secret fields are blocked."""
    try:
        return _get_controller().run("fill", _chat_id(runtime), field, value)
    except BrowserToolError as exc:
        return _render_browser_error(exc)


@tool
def browser_select_option(
    field: str,
    option: str,
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """Choose one exact option in a visible, non-sensitive labelled select menu."""
    try:
        return _get_controller().run(
            "select_option",
            _chat_id(runtime),
            field,
            option,
        )
    except BrowserToolError as exc:
        return _render_browser_error(exc)


@tool
def browser_click(
    target: str,
    role: Literal["link", "button", "checkbox"],
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """Click a safe exact link; high-impact links, buttons, and checkboxes need confirmation."""
    try:
        return _get_controller().run("click", _chat_id(runtime), target, role)
    except BrowserToolError as exc:
        return _render_browser_error(exc)


@tool
def browser_confirm_click(
    confirmation_code: str,
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """Confirm a prepared button click only when the latest user message is exactly `BROWSER CONFIRM CODE`."""
    code = confirmation_code.strip().upper()
    if not code or _latest_user_text(runtime) != f"BROWSER CONFIRM {code}":
        return (
            "Button was not clicked. The owner must review the page and reply in a separate "
            "message with exactly `BROWSER CONFIRM <code>`."
        )
    try:
        return _get_controller().run(
            "confirm_click",
            _chat_id(runtime),
            code,
            _latest_user_text(runtime),
            _allowed_browser_hosts(get_settings()),
        )
    except BrowserToolError as exc:
        return _render_browser_error(exc)


@tool
def browser_close(runtime: ToolRuntime[AssistantContext]) -> str:
    """Close this conversation's visible browser session and discard pending clicks."""
    try:
        return _get_controller().run("close", _chat_id(runtime))
    except BrowserToolError as exc:
        return _render_browser_error(exc)


BROWSER_TOOLS = [
    browser_manage_domains,
    browser_open,
    browser_inspect,
    browser_fill,
    browser_select_option,
    browser_click,
    browser_confirm_click,
    browser_close,
]

__all__ = [
    "BROWSER_TOOLS",
    "BrowserController",
    "BrowserToolError",
    "close_browser_sessions",
]

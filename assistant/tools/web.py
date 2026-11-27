from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from langchain.tools import tool

from ..config import get_settings

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


def _assert_public_url(url: str) -> str:
    """Reject non-http(s) schemes and internal/private addresses (SSRF guard)."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only http:// and https:// URLs are allowed.")
    if not parsed.hostname:
        raise ValueError("URL has no hostname.")

    try:
        infos = socket.getaddrinfo(parsed.hostname, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host {parsed.hostname!r}.") from exc

    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            raise ValueError("Refusing to fetch private or internal addresses.")
    return url.strip()


@tool
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web (DuckDuckGo) and return titles, URLs and snippets.

    Use this for current events, prices, documentation, or anything you are not
    certain about. Follow up with `fetch_url` when a snippet is not enough.

    Args:
        query: The search query.
        max_results: How many results to return (1-10).
    """
    max_results = max(1, min(int(max_results), 10))

    # DuckDuckGo occasionally returns an empty page for one backend; try a few.
    results: list[dict] = []
    last_error: Exception | None = None
    for backend in (None, "html", "lite", "bing"):
        try:
            from ddgs import DDGS

            kwargs: dict = {"max_results": max_results}
            if backend:
                kwargs["backend"] = backend
            with DDGS() as ddgs:
                results = ddgs.text(query, **kwargs) or []
            if results:
                break
        except Exception as exc:  # network, rate limit, parser change...
            last_error = exc

    if not results:
        if last_error is not None:
            return f"web_search failed: {type(last_error).__name__}: {last_error}"
        return f"No results for {query!r}."

    lines: list[str] = []
    for i, item in enumerate(results, 1):
        title = (item.get("title") or "").strip()
        href = (item.get("href") or item.get("url") or "").strip()
        body = re.sub(r"\s+", " ", item.get("body") or "").strip()
        lines.append(f"{i}. {title}\n   {href}\n   {body}")
    return "\n\n".join(lines)


@tool
def fetch_url(url: str) -> str:
    """Download a public web page and return its readable text (HTML stripped).

    Use after `web_search` when you need the full content of a page.

    Args:
        url: Absolute http(s) URL.
    """
    settings = get_settings()
    try:
        safe_url = _assert_public_url(url)
    except ValueError as exc:
        return f"fetch_url refused: {exc}"

    try:
        with httpx.Client(
            follow_redirects=True,
            timeout=settings.http_timeout,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            response = client.get(safe_url)
            response.raise_for_status()
    except Exception as exc:
        return f"fetch_url failed: {type(exc).__name__}: {exc}"

    content_type = response.headers.get("content-type", "")
    if "html" not in content_type and "text" not in content_type:
        return f"Refused non-text content: {content_type or 'unknown'}"

    raw = response.content[:2_000_000].decode(response.encoding or "utf-8", errors="replace")

    if "html" in content_type:
        soup = BeautifulSoup(raw, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
            tag.decompose()
        text = soup.get_text(" ", strip=True)
    else:
        text = raw

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if len(text) > settings.max_fetch_chars:
        text = text[: settings.max_fetch_chars] + "\n\n[... truncated ...]"
    return f"URL: {response.url}\n\n{text}"

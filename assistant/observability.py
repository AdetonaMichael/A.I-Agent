"""Logging, alerting and exception hooks.

Errors used to disappear into container logs. This module can forward ERROR and
CRITICAL records to the owner's Telegram chat, with redaction and throttling so
one broken turn cannot become an alert storm.
"""

from __future__ import annotations

import hashlib
import json
import logging
import queue
import re
import sys
import threading
import time
import urllib.request
from typing import Any

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

_alert_handler: "TelegramAlertHandler | None" = None
_hooks_installed = False
TOKEN_PATTERN = re.compile(r"\b\d{6,}:[A-Za-z0-9_-]{30,}\b")
BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}", re.IGNORECASE)


def _secret_values(settings: Settings) -> list[str]:
    candidates = [
        settings.telegram_bot_token,
        settings.api_token,
        settings.groq_api_key,
        settings.google_api_key,
        settings.openrouter_api_key,
        settings.openai_api_key,
        (
            settings.acceding_titans_mcp_token.get_secret_value()
            if settings.acceding_titans_mcp_token
            else None
        ),
        (
            settings.mail_smtp_password.get_secret_value()
            if settings.mail_smtp_password
            else None
        ),
    ]
    return [value for value in candidates if value and len(value) >= 8]


def redact(text: str, settings: Settings | None = None) -> str:
    """Remove configured secrets and common token shapes from a message."""
    for secret in _secret_values(settings or get_settings()):
        text = text.replace(secret, "<redacted>")
    text = TOKEN_PATTERN.sub("<redacted-telegram-token>", text)
    text = BEARER_PATTERN.sub(r"\1<redacted>", text)
    return text


def _send_telegram(token: str, chat_id: str, text: str) -> None:
    payload = json.dumps({"chat_id": chat_id, "text": text[:3800]}).encode("utf-8")
    request = urllib.request.Request(
        f"https://api.telegram.org/bot{token}/sendMessage",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=15):
        return


class TelegramAlertHandler(logging.Handler):
    """Forward ERROR+ records to Telegram without blocking the caller."""

    def __init__(
        self,
        *,
        token: str,
        chat_ids: list[str],
        interface: str,
        min_interval_seconds: int = 300,
    ) -> None:
        super().__init__(level=logging.ERROR)
        self._token = token
        self._chat_ids = chat_ids
        self._interface = interface
        self._min_interval = max(0, min_interval_seconds)
        self._queue: queue.Queue[str] = queue.Queue(maxsize=100)
        self._seen: dict[str, float] = {}
        self._seen_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._worker,
            name="telegram-alerts",
            daemon=True,
        )
        self._thread.start()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.name.startswith("assistant.observability"):
                return
            message = self.format(record)
            fingerprint = hashlib.sha256(
                f"{record.name}|{record.levelname}|{message[:300]}".encode(
                    "utf-8", "replace"
                )
            ).hexdigest()
            now = time.monotonic()
            with self._seen_lock:
                last = self._seen.get(fingerprint)
                if last is not None and now - last < self._min_interval:
                    return
                self._seen[fingerprint] = now
                if len(self._seen) > 200:
                    cutoff = now - max(self._min_interval, 3600)
                    self._seen = {
                        key: value for key, value in self._seen.items() if value >= cutoff
                    }

            text = (
                f"🚨 Remonode Assistant ({self._interface})\n"
                f"{record.levelname} in {record.name}\n\n{message}"
            )
            try:
                self._queue.put_nowait(redact(text))
            except queue.Full:
                return
        except Exception:  # pragma: no cover - never let logging crash the app
            self.handleError(record)

    def _worker(self) -> None:
        while True:
            text = self._queue.get()
            for chat_id in self._chat_ids:
                try:
                    _send_telegram(self._token, chat_id, text)
                except Exception:
                    # Do not log here: it would feed the alert handler itself.
                    print(
                        "telegram alert delivery failed",
                        file=sys.stderr,
                    )


def configure_logging(interface: str) -> None:
    """Install a consistent console format and, optionally, Telegram alerts."""
    global _alert_handler

    settings = get_settings()
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if not root.handlers:
        console = logging.StreamHandler()
        console.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root.addHandler(console)

    if _alert_handler is not None:
        return
    if not settings.alerts_enabled or not settings.telegram_bot_token:
        return

    chat_ids = [str(chat_id) for chat_id in sorted(settings.allowed_telegram_ids)]
    if not chat_ids:
        return

    handler = TelegramAlertHandler(
        token=settings.telegram_bot_token,
        chat_ids=chat_ids,
        interface=interface,
        min_interval_seconds=settings.alert_min_interval_seconds,
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root.addHandler(handler)
    _alert_handler = handler


def install_exception_hooks(loop: Any = None) -> None:
    """Log unhandled exceptions so they reach the alert handler."""
    global _hooks_installed
    if _hooks_installed:
        return
    _hooks_installed = True

    def _handle_exception(exc_type, exc, tb):  # type: ignore[no-untyped-def]
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        logging.getLogger("assistant").critical(
            "Unhandled exception", exc_info=(exc_type, exc, tb)
        )

    sys.excepthook = _handle_exception

    if loop is not None:
        def _handle_task(loop: Any, context: dict[str, Any]) -> None:
            exc = context.get("exception")
            message = context.get("message", "Unhandled asyncio error")
            if exc is None:
                logging.getLogger("assistant").error(message)
            else:
                logging.getLogger("assistant").error(
                    message, exc_info=(type(exc), exc, exc.__traceback__)
                )

        loop.set_exception_handler(_handle_task)

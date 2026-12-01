"""Reminder tools. Delivery is handled by the interface that is running
(CLI background loop, FastAPI pull endpoint, or Telegram bot)."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain.tools import ToolRuntime, tool

from ..config import get_settings
from ..context import AssistantContext
from ..db import get_db

_RELATIVE = re.compile(
    r"^in\s+(\d+)\s*(s|sec|secs|second|seconds|m|min|mins|minute|minutes|"
    r"h|hr|hrs|hour|hours|d|day|days|w|week|weeks)$",
    re.IGNORECASE,
)
_UNIT_SECONDS = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
    "w": 604800, "week": 604800, "weeks": 604800,
}


def _tz() -> ZoneInfo:
    try:
        return ZoneInfo(get_settings().timezone)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


def _chat_id(runtime: ToolRuntime[AssistantContext]) -> str:
    context = getattr(runtime, "context", None)
    return getattr(context, "chat_id", None) or "default"


def parse_when(when: str, now: datetime | None = None) -> datetime:
    """Parse a time expression into an aware UTC datetime.

    Supported: ISO-8601, "in 30 minutes", "today 18:00", "tomorrow 09:30",
    "friday 14:00", "noon", and a bare "HH:MM".
    """
    tz = _tz()
    now = (now or datetime.now(tz)).astimezone(tz)
    text = when.strip().lower()

    match = _RELATIVE.match(text)
    if match:
        amount, unit = int(match.group(1)), match.group(2).lower()
        return (now + timedelta(seconds=amount * _UNIT_SECONDS[unit])).astimezone(timezone.utc)

    if text in {"noon", "midday"}:
        target = now.replace(hour=12, minute=0, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return target.astimezone(timezone.utc)

    day_offsets = {"today": 0, "tomorrow": 1}
    weekdays = {
        "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
        "friday": 4, "saturday": 5, "sunday": 6,
    }
    clock = r"(\d{1,2}):(\d{2})"

    match = re.fullmatch(rf"(today|tomorrow)\s+{clock}", text)
    if match:
        hour, minute = int(match.group(2)), int(match.group(3))
        target = (now + timedelta(days=day_offsets[match.group(1)])).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        return target.astimezone(timezone.utc)

    match = re.fullmatch(rf"({'|'.join(weekdays)})\s+{clock}", text)
    if match:
        days_ahead = (weekdays[match.group(1)] - now.weekday()) % 7
        hour, minute = int(match.group(2)), int(match.group(3))
        target = (now + timedelta(days=days_ahead)).replace(
            hour=hour, minute=minute, second=0, microsecond=0
        )
        if target <= now:
            target += timedelta(days=7)
        return target.astimezone(timezone.utc)

    match = re.fullmatch(clock, text)
    if match:
        hour, minute = int(match.group(1)), int(match.group(2))
        target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if target <= now:
            target += timedelta(days=1)
        return target.astimezone(timezone.utc)

    # ISO-8601 (naive values are interpreted in the configured timezone)
    parsed = datetime.fromisoformat(when.strip())
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=tz)
    return parsed.astimezone(timezone.utc)


@tool
def create_reminder(when: str, text: str, runtime: ToolRuntime[AssistantContext]) -> str:
    """Schedule a reminder that will be delivered to the user later.

    Args:
        when: When to fire. Accepts "in 20 minutes", "in 2 hours", "today 18:00",
            "tomorrow 09:30", "friday 14:00", or an ISO timestamp like
            "2026-12-01T09:00".
        text: What to remind the user about.
    """
    try:
        due = parse_when(when)
    except Exception:
        return (
            f"Could not understand the time {when!r}. Use e.g. 'in 20 minutes', "
            f"'tomorrow 09:30', or '2026-12-01T09:00'."
        )

    tz = _tz()
    local_due = due.astimezone(tz)
    if local_due <= datetime.now(tz):
        return "That time is in the past - pick a future time."

    reminder_id = get_db().add_reminder(_chat_id(runtime), text, due)
    return (
        f"Reminder #{reminder_id} set for {local_due.strftime('%A %d %B %Y at %H:%M %Z')}: {text}"
    )


@tool
def list_reminders(
    runtime: ToolRuntime[AssistantContext], request: str = ""
) -> str:
    """List the user's reminders (pending and already delivered).

    Args:
        request: Compatibility field; leave empty.
    """
    rows = get_db().list_reminders(_chat_id(runtime))
    if not rows:
        return "No reminders."
    tz = _tz()
    lines = []
    for row in rows:
        local = datetime.fromisoformat(row["due_at"]).astimezone(tz)
        status = "sent" if row["sent"] else "pending"
        lines.append(f"#{row['id']} [{status}] {local:%Y-%m-%d %H:%M} - {row['text']}")
    return "\n".join(lines)


@tool
def cancel_reminder(reminder_id: int, runtime: ToolRuntime[AssistantContext]) -> str:
    """Cancel a pending reminder by its numeric id.

    Args:
        reminder_id: The id shown by `list_reminders` or `create_reminder`.
    """
    ok = get_db().cancel_reminder(int(reminder_id), _chat_id(runtime))
    return f"Cancelled reminder #{reminder_id}." if ok else f"No reminder #{reminder_id} found."

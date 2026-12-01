from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain.tools import tool

from ..config import get_settings


def _tz() -> ZoneInfo:
    name = get_settings().timezone
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return ZoneInfo("UTC")


@tool
def current_time(request: str = "") -> str:
    """Return the user's current local date and time, including the timezone.

    Use this whenever the answer depends on "now" (today, tomorrow, deadlines,
    how long ago something happened). Never guess the current date.

    Args:
        request: Compatibility field; leave empty.
    """
    now = datetime.now(_tz())
    return now.strftime("%A, %d %B %Y at %H:%M:%S %Z (UTC%z)")

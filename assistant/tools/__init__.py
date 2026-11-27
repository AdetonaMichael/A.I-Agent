from __future__ import annotations

from langchain_core.tools import BaseTool

from .files import list_files, read_file, write_file
from .notes import forget, recall, remember
from .reminders import cancel_reminder, create_reminder, list_reminders
from .time_tools import current_time
from .web import fetch_url, web_search

ALL_TOOLS: list[BaseTool] = [
    web_search,
    fetch_url,
    current_time,
    remember,
    recall,
    forget,
    read_file,
    write_file,
    list_files,
    create_reminder,
    list_reminders,
    cancel_reminder,
]

__all__ = [
    "ALL_TOOLS",
    "web_search",
    "fetch_url",
    "current_time",
    "remember",
    "recall",
    "forget",
    "read_file",
    "write_file",
    "list_files",
    "create_reminder",
    "list_reminders",
    "cancel_reminder",
]

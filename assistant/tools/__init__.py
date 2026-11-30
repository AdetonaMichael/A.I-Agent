from __future__ import annotations

from langchain_core.tools import BaseTool

from .email import (
    add_email_contact,
    cancel_email_draft,
    forget_email_contact,
    list_email_contacts,
    prepare_bulk_email,
    prepare_email,
    remove_email_contact,
    send_prepared_email,
)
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
    add_email_contact,
    list_email_contacts,
    remove_email_contact,
    forget_email_contact,
    prepare_email,
    prepare_bulk_email,
    send_prepared_email,
    cancel_email_draft,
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
    "add_email_contact",
    "list_email_contacts",
    "remove_email_contact",
    "forget_email_contact",
    "prepare_email",
    "prepare_bulk_email",
    "send_prepared_email",
    "cancel_email_draft",
]

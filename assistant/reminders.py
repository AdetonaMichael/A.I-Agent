from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from .db import Database

Sender = Callable[[str, str], Awaitable[None]]


class ReminderRunner:
    """Polls SQLite for due reminders and hands them to a sender callback."""

    def __init__(self, db: Database, send: Sender, interval: float = 20.0) -> None:
        self.db = db
        self.send = send
        self.interval = interval
        self._task: asyncio.Task | None = None

    async def _loop(self) -> None:
        while True:
            try:
                for reminder in self.db.due_reminders():
                    try:
                        await self.send(
                            reminder["chat_id"],
                            f"Reminder: {reminder['text']}",
                        )
                    except Exception:
                        # Never let one bad delivery kill the loop; retry next tick.
                        continue
                    self.db.mark_reminder_sent(reminder["id"])
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(self.interval)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

"""SQLite persistence: long-term notes and reminders.

Deliberately dependency-free (stdlib sqlite3) so the agent works on any VPS.
Every call opens its own short-lived connection, which keeps it safe to use
from sync tools, async handlers and background tasks alike.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id    TEXT NOT NULL,
    text       TEXT NOT NULL,
    due_at     TEXT NOT NULL,
    sent       INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reminders_due ON reminders (sent, due_at);
"""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    """Fixed-width UTC ISO string so lexical comparisons are chronological."""
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._connect()) as conn, conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # ------------------------------------------------------------------ notes
    def remember(self, key: str, value: str) -> None:
        key = key.strip()
        if not key:
            raise ValueError("key must not be empty")
        now = iso(utcnow())
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO memories (key, value, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value,
                                               updated_at = excluded.updated_at
                """,
                (key, value, now, now),
            )

    def recall(self, query: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            if query:
                like = f"%{query.strip()}%"
                rows = conn.execute(
                    """
                    SELECT key, value, updated_at FROM memories
                    WHERE key LIKE ? OR value LIKE ?
                    ORDER BY updated_at DESC LIMIT ?
                    """,
                    (like, like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT key, value, updated_at FROM memories "
                    "ORDER BY updated_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def forget(self, key: str) -> bool:
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute("DELETE FROM memories WHERE key = ?", (key.strip(),))
            return cur.rowcount > 0

    # -------------------------------------------------------------- reminders
    def add_reminder(self, chat_id: str, text: str, due_at: datetime) -> int:
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "INSERT INTO reminders (chat_id, text, due_at, created_at) "
                "VALUES (?, ?, ?, ?)",
                (chat_id, text, iso(due_at), iso(utcnow())),
            )
            return int(cur.lastrowid)

    def due_reminders(self, now: datetime | None = None) -> list[dict[str, Any]]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, chat_id, text, due_at FROM reminders "
                "WHERE sent = 0 AND due_at <= ? ORDER BY due_at",
                (iso(now or utcnow()),),
            ).fetchall()
        return [dict(row) for row in rows]

    def take_due_reminders(self, chat_id: str) -> list[dict[str, Any]]:
        """Return due reminders for one chat and mark them delivered (pull model)."""
        with self._lock, closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT id, chat_id, text, due_at FROM reminders "
                "WHERE sent = 0 AND chat_id = ? AND due_at <= ? ORDER BY due_at",
                (chat_id, iso(utcnow())),
            ).fetchall()
            for row in rows:
                conn.execute("UPDATE reminders SET sent = 1 WHERE id = ?", (row["id"],))
        return [dict(row) for row in rows]

    def mark_reminder_sent(self, reminder_id: int) -> None:
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute("UPDATE reminders SET sent = 1 WHERE id = ?", (reminder_id,))

    def list_reminders(self, chat_id: str | None = None) -> list[dict[str, Any]]:
        sql = "SELECT id, chat_id, text, due_at, sent FROM reminders"
        params: tuple[Any, ...] = ()
        if chat_id is not None:
            sql += " WHERE chat_id = ?"
            params = (chat_id,)
        sql += " ORDER BY sent, due_at"
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def cancel_reminder(self, reminder_id: int, chat_id: str | None = None) -> bool:
        sql = "DELETE FROM reminders WHERE id = ?"
        params: list[Any] = [reminder_id]
        if chat_id is not None:
            sql += " AND chat_id = ?"
            params.append(chat_id)
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(sql, params)
            return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Process-wide instance used by the tools (set once at startup).
# ---------------------------------------------------------------------------
_db: Database | None = None


def init_db(path: str | Path) -> Database:
    global _db
    _db = Database(path)
    return _db


def get_db() -> Database:
    if _db is None:
        raise RuntimeError("Database not initialised - call init_db() at startup")
    return _db

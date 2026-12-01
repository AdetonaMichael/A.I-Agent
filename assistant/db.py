"""SQLite persistence: long-term notes and reminders.

Deliberately dependency-free (stdlib sqlite3) so the agent works on any VPS.
Every call opens its own short-lived connection, which keeps it safe to use
from sync tools, async handlers and background tasks alike.
"""

from __future__ import annotations

import hmac
import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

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

CREATE TABLE IF NOT EXISTS conversation_threads (
    session_key TEXT PRIMARY KEY,
    thread_id   TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS browser_allowed_domains (
    domain     TEXT PRIMARY KEY COLLATE NOCASE,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS email_contacts (
    email            TEXT PRIMARY KEY COLLATE NOCASE,
    name             TEXT NOT NULL DEFAULT '',
    consent_evidence TEXT NOT NULL,
    subscribed       INTEGER NOT NULL DEFAULT 1,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    CHECK (subscribed = 0 OR length(trim(consent_evidence)) > 0)
);

CREATE INDEX IF NOT EXISTS idx_email_contacts_subscribed
    ON email_contacts (subscribed, email);

CREATE TABLE IF NOT EXISTS email_drafts (
    id                TEXT PRIMARY KEY,
    chat_id           TEXT NOT NULL,
    kind              TEXT NOT NULL CHECK (kind IN ('individual', 'bulk')),
    recipients_json   TEXT NOT NULL,
    subject           TEXT NOT NULL,
    body              TEXT NOT NULL,
    confirmation_hash TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    expires_at        TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'pending'
                      CHECK (status IN ('pending', 'sending', 'sent', 'failed', 'cancelled', 'expired')),
    sent_at           TEXT
);

CREATE INDEX IF NOT EXISTS idx_email_drafts_pending
    ON email_drafts (chat_id, status, expires_at);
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
        self.expire_email_drafts()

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

    def get_conversation_thread(
        self,
        session_key: str,
        *,
        reset: bool = False,
        initial_thread_id: str | None = None,
    ) -> str:
        normalized_key = session_key.strip()
        if not normalized_key:
            raise ValueError("session_key must not be empty")
        with self._lock, closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT thread_id FROM conversation_threads WHERE session_key = ?",
                (normalized_key,),
            ).fetchone()
            if row is not None and not reset:
                return str(row["thread_id"])

            thread_id = initial_thread_id or f"{normalized_key}:{uuid4().hex}"
            conn.execute(
                """
                INSERT INTO conversation_threads (session_key, thread_id, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_key) DO UPDATE SET
                    thread_id = excluded.thread_id,
                    updated_at = excluded.updated_at
                """,
                (normalized_key, thread_id, iso(utcnow())),
            )
            return thread_id

    def list_browser_domains(self) -> list[str]:
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT domain FROM browser_allowed_domains ORDER BY domain COLLATE NOCASE"
            ).fetchall()
        return [str(row["domain"]) for row in rows]

    def add_browser_domain(self, domain: str) -> bool:
        with self._lock, closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO browser_allowed_domains (domain, created_at) "
                "VALUES (?, ?)",
                (domain, iso(utcnow())),
            )
            return cursor.rowcount == 1

    def remove_browser_domain(self, domain: str) -> bool:
        with self._lock, closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "DELETE FROM browser_allowed_domains WHERE domain = ?",
                (domain,),
            )
            return cursor.rowcount == 1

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

    # --------------------------------------------------------------- email
    def add_email_contact(self, email: str, name: str, consent_evidence: str) -> None:
        if not consent_evidence.strip():
            raise ValueError("email contact requires explicit consent evidence")
        now = iso(utcnow())
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO email_contacts
                    (email, name, consent_evidence, subscribed, created_at, updated_at)
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(email) DO UPDATE SET
                    name = excluded.name,
                    consent_evidence = excluded.consent_evidence,
                    subscribed = 1,
                    updated_at = excluded.updated_at
                """,
                (email, name, consent_evidence, now, now),
            )

    def list_email_contacts(self, *, subscribed_only: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT email, name, subscribed, created_at, updated_at FROM email_contacts"
        if subscribed_only:
            sql += " WHERE subscribed = 1"
        sql += " ORDER BY name COLLATE NOCASE, email COLLATE NOCASE"
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(row) for row in rows]

    def unsubscribe_email_contact(self, email: str) -> bool:
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE email_contacts SET subscribed = 0, name = '', "
                "consent_evidence = '', updated_at = ? "
                "WHERE email = ? AND subscribed = 1",
                (iso(utcnow()), email),
            )
            return cur.rowcount > 0

    def forget_email_contact(self, email: str) -> bool:
        normalized_email = email.casefold()
        with self._lock, closing(self._connect()) as conn, conn:
            for row in conn.execute(
                "SELECT id, recipients_json FROM email_drafts WHERE status = 'sending'"
            ):
                if normalized_email in {
                    address.casefold() for address in json.loads(row["recipients_json"])
                }:
                    raise ValueError("A message to this address is currently being sent.")

            pending_rows = conn.execute(
                "SELECT id, recipients_json FROM email_drafts WHERE status = 'pending'"
            ).fetchall()
            for row in pending_rows:
                recipients = json.loads(row["recipients_json"])
                if normalized_email in {address.casefold() for address in recipients}:
                    conn.execute(
                        """
                        UPDATE email_drafts
                        SET status = 'cancelled', recipients_json = '[]', subject = '',
                            body = '', confirmation_hash = ''
                        WHERE id = ?
                        """,
                        (row["id"],),
                    )

            cur = conn.execute("DELETE FROM email_contacts WHERE email = ?", (email,))
            return cur.rowcount > 0

    def create_email_draft(
        self,
        *,
        draft_id: str,
        chat_id: str,
        kind: str,
        recipients: list[str],
        subject: str,
        body: str,
        confirmation_hash: str,
        created_at: datetime,
        expires_at: datetime,
    ) -> None:
        self.expire_email_drafts(now=created_at)
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO email_drafts
                    (id, chat_id, kind, recipients_json, subject, body,
                     confirmation_hash, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft_id,
                    chat_id,
                    kind,
                    json.dumps(recipients),
                    subject,
                    body,
                    confirmation_hash,
                    iso(created_at),
                    iso(expires_at),
                ),
            )

    def expire_email_drafts(self, now: datetime | None = None) -> None:
        with self._lock, closing(self._connect()) as conn, conn:
            conn.execute(
                """
                UPDATE email_drafts
                SET status = 'expired', recipients_json = '[]', subject = '',
                    body = '', confirmation_hash = ''
                WHERE status = 'pending' AND expires_at <= ?
                """,
                (iso(now or utcnow()),),
            )

    def claim_email_draft(
        self,
        *,
        draft_id: str,
        chat_id: str,
        confirmation_hash: str,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        current_time = now or utcnow()
        with self._lock, closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT * FROM email_drafts WHERE id = ?",
                (draft_id,),
            ).fetchone()
            if row is None or row["chat_id"] != chat_id:
                raise ValueError("Email draft not found for this conversation.")
            if row["status"] != "pending":
                raise ValueError(f"Email draft is already {row['status']}.")
            if row["expires_at"] <= iso(current_time):
                conn.execute(
                    "UPDATE email_drafts SET status = 'expired', recipients_json = '[]', "
                    "subject = '', body = '', confirmation_hash = '' WHERE id = ?",
                    (draft_id,),
                )
                conn.commit()
                raise ValueError("Email draft expired; prepare a new draft.")
            if not hmac.compare_digest(row["confirmation_hash"], confirmation_hash):
                raise ValueError("Confirmation code does not match this draft.")

            recipients = json.loads(row["recipients_json"])
            if row["kind"] == "bulk":
                active_rows = conn.execute(
                    "SELECT email FROM email_contacts WHERE subscribed = 1"
                ).fetchall()
                active_addresses = {item["email"].casefold() for item in active_rows}
                if any(address.casefold() not in active_addresses for address in recipients):
                    conn.execute(
                        "UPDATE email_drafts SET status = 'expired', recipients_json = '[]', "
                        "subject = '', body = '', confirmation_hash = '' WHERE id = ?",
                        (draft_id,),
                    )
                    conn.commit()
                    raise ValueError(
                        "The opted-in contact list changed after preview; prepare a new draft."
                    )

            cur = conn.execute(
                "UPDATE email_drafts SET status = 'sending' "
                "WHERE id = ? AND status = 'pending'",
                (draft_id,),
            )
            if cur.rowcount != 1:
                raise ValueError("Email draft is no longer available to send.")
            result = dict(row)
            result["recipients"] = recipients
            return result

    def finish_email_draft(self, draft_id: str, *, sent: bool) -> None:
        status = "sent" if sent else "failed"
        sent_at = iso(utcnow()) if sent else None
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE email_drafts SET status = ?, sent_at = ?, recipients_json = '[]', "
                "subject = '', body = '', confirmation_hash = '' "
                "WHERE id = ? AND status = 'sending'",
                (status, sent_at, draft_id),
            )
            if cur.rowcount != 1:
                raise RuntimeError(f"Could not mark email draft {draft_id} as {status}.")

    def cancel_email_draft(self, draft_id: str, chat_id: str) -> bool:
        self.expire_email_drafts()
        with self._lock, closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE email_drafts SET status = 'cancelled', recipients_json = '[]', "
                "subject = '', body = '', confirmation_hash = '' "
                "WHERE id = ? AND chat_id = ? AND status = 'pending'",
                (draft_id, chat_id),
            )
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

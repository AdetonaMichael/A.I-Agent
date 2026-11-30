from __future__ import annotations

import hashlib
import sqlite3
from datetime import timedelta
from types import SimpleNamespace

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from assistant.config import Settings
from assistant.context import AssistantContext
from assistant.db import Database, utcnow
from assistant.graph import build_graph
from assistant.tools import email as email_tools


def _settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        data_dir=tmp_path,
        mail_smtp_host="smtp.example.test",
        mail_smtp_port=587,
        mail_smtp_username="sender@example.test",
        mail_smtp_password="test-password",
        mail_from_address="sender@example.test",
    )


def _runtime(chat_id: str, message: str) -> SimpleNamespace:
    return SimpleNamespace(
        context=AssistantContext(chat_id=chat_id),
        state={"messages": [HumanMessage(content=message)]},
    )


def test_email_contacts_require_consent_and_unsubscribe(tmp_path) -> None:
    db = Database(tmp_path / "assistant.db")

    with pytest.raises(ValueError, match="consent evidence"):
        db.add_email_contact("alex@example.com", "Alex", "")

    db.add_email_contact(
        "Alex@Example.com", "Alex", "Opted in through the signup form."
    )
    assert db.list_email_contacts()[0]["email"] == "Alex@Example.com"
    assert db.unsubscribe_email_contact("alex@example.com") is True
    assert db.list_email_contacts() == []
    assert db.list_email_contacts(subscribed_only=False)[0]["subscribed"] == 0
    with sqlite3.connect(db.path) as conn:
        privacy_fields = conn.execute(
            "SELECT name, consent_evidence FROM email_contacts"
        ).fetchone()
    assert privacy_fields == ("", "")

    db.add_email_contact(
        "alex@example.com", "Alex", "Confirmed subscription by email."
    )
    assert len(db.list_email_contacts()) == 1


def test_email_draft_is_chat_scoped_expiring_and_single_use(tmp_path) -> None:
    db = Database(tmp_path / "assistant.db")
    now = utcnow()
    common = {
        "draft_id": "DRAFT123",
        "chat_id": "tg:123",
        "kind": "individual",
        "recipients": ["alex@example.com"],
        "subject": "Hello",
        "body": "Message",
        "confirmation_hash": hashlib.sha256(b"ABCD1234").hexdigest(),
        "created_at": now,
        "expires_at": now + timedelta(minutes=10),
    }
    db.create_email_draft(**common)

    with pytest.raises(ValueError, match="not found"):
        db.claim_email_draft(
            draft_id="DRAFT123",
            chat_id="tg:456",
            confirmation_hash=common["confirmation_hash"],
            now=now,
        )

    claimed = db.claim_email_draft(
        draft_id="DRAFT123",
        chat_id="tg:123",
        confirmation_hash=common["confirmation_hash"],
        now=now,
    )
    assert claimed["recipients"] == ["alex@example.com"]
    db.finish_email_draft("DRAFT123", sent=True)

    with pytest.raises(ValueError, match="already sent"):
        db.claim_email_draft(
            draft_id="DRAFT123",
            chat_id="tg:123",
            confirmation_hash=common["confirmation_hash"],
            now=now,
        )
    with sqlite3.connect(db.path) as conn:
        payload = conn.execute(
            "SELECT recipients_json, subject, body, confirmation_hash "
            "FROM email_drafts WHERE id = 'DRAFT123'"
        ).fetchone()
    assert payload == ("[]", "", "", "")


def test_forgetting_contact_cancels_pending_drafts_and_erases_pii(tmp_path) -> None:
    db = Database(tmp_path / "assistant.db")
    db.add_email_contact(
        "alex@example.com", "Alex", "Opted in through the signup form."
    )
    now = utcnow()
    db.create_email_draft(
        draft_id="BULK123",
        chat_id="tg:123",
        kind="bulk",
        recipients=["alex@example.com"],
        subject="Hello",
        body="Private draft content",
        confirmation_hash=hashlib.sha256(b"ABCD1234").hexdigest(),
        created_at=now,
        expires_at=now + timedelta(minutes=10),
    )

    assert db.forget_email_contact("alex@example.com") is True
    assert db.list_email_contacts(subscribed_only=False) == []
    with sqlite3.connect(db.path) as conn:
        draft = conn.execute(
            "SELECT status, recipients_json, subject, body, confirmation_hash "
            "FROM email_drafts WHERE id = 'BULK123'"
        ).fetchone()
    assert draft == ("cancelled", "[]", "", "", "")


def test_bulk_draft_contains_only_opted_in_contacts_and_masks_addresses(
    tmp_path, monkeypatch
) -> None:
    db = Database(tmp_path / "assistant.db")
    db.add_email_contact("alex@example.com", "Alex", "Opted in by signup.")
    db.add_email_contact("sam@example.com", "Sam", "Opted in by signup.")
    db.unsubscribe_email_contact("sam@example.com")
    monkeypatch.setattr(email_tools, "get_db", lambda: db)

    result = email_tools.prepare_bulk_email.func(
        subject="A note",
        body="Hello there.",
        runtime=_runtime("cli", "Prepare a bulk email."),
    )

    assert "1 opted-in contact" in result
    assert "a***@example.com" in result
    assert "alex@example.com" not in result
    assert "sam@example.com" not in result
    with sqlite3.connect(db.path) as conn:
        recipients = conn.execute(
            "SELECT recipients_json FROM email_drafts"
        ).fetchone()[0]
    assert recipients == '["alex@example.com"]'


def test_bulk_draft_enforces_recipient_limit(tmp_path, monkeypatch) -> None:
    db = Database(tmp_path / "assistant.db")
    for index in range(email_tools.MAX_BULK_RECIPIENTS + 1):
        db.add_email_contact(
            f"user{index}@example.com",
            f"User {index}",
            "Opted in through the signup form.",
        )
    monkeypatch.setattr(email_tools, "get_db", lambda: db)

    result = email_tools.prepare_bulk_email.func(
        subject="A note",
        body="Hello there.",
        runtime=_runtime("cli", "Prepare a bulk email."),
    )

    assert "above the 25-recipient limit" in result
    with sqlite3.connect(db.path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM email_drafts").fetchone()[0] == 0


def test_send_requires_code_in_a_separate_user_message(tmp_path, monkeypatch) -> None:
    db = Database(tmp_path / "assistant.db")
    settings = _settings(tmp_path)
    code = "ABCD1234"
    now = utcnow()
    db.create_email_draft(
        draft_id="DRAFT456",
        chat_id="tg:123",
        kind="individual",
        recipients=["alex@example.com"],
        subject="Hello",
        body="Message",
        confirmation_hash=hashlib.sha256(code.encode()).hexdigest(),
        created_at=now,
        expires_at=now + timedelta(minutes=10),
    )

    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):  # noqa: ANN001
            self.connection = (host, port, timeout)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def ehlo(self):
            return None

        def starttls(self, context):  # noqa: ANN001
            self.tls_context = context

        def login(self, username, password):  # noqa: ANN001
            self.credentials = (username, password)

        def send_message(self, message, to_addrs):  # noqa: ANN001
            sent.append((message["To"], to_addrs))

    monkeypatch.setattr(email_tools, "get_db", lambda: db)
    monkeypatch.setattr(email_tools, "get_settings", lambda: settings)
    monkeypatch.setattr(email_tools.smtplib, "SMTP", FakeSMTP)

    tool = email_tools.send_prepared_email.func
    not_confirmed = tool(
        draft_id="DRAFT456",
        confirmation_code=code,
        runtime=_runtime("tg:123", "Please send the draft."),
    )
    assert "Email not sent" in not_confirmed
    assert sent == []

    confirmed = tool(
        draft_id="DRAFT456",
        confirmation_code=code,
        runtime=_runtime("tg:123", f"SEND {code}"),
    )
    assert "sent successfully to 1 recipient" in confirmed
    assert len(sent) == 1
    assert sent[0] == ("alex@example.com", ["alex@example.com"])


def test_agent_cannot_send_a_draft_before_user_confirms(tmp_path, monkeypatch) -> None:
    db = Database(tmp_path / "assistant.db")
    settings = _settings(tmp_path)
    code = "ABCD1234"
    now = utcnow()
    db.create_email_draft(
        draft_id="DRAFT789",
        chat_id="tg:123",
        kind="individual",
        recipients=["alex@example.com"],
        subject="Hello",
        body="Message",
        confirmation_hash=hashlib.sha256(code.encode()).hexdigest(),
        created_at=now,
        expires_at=now + timedelta(minutes=10),
    )
    sent = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):  # noqa: ANN001
            self.connection = (host, port, timeout)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def ehlo(self):
            return None

        def starttls(self, context):  # noqa: ANN001
            self.tls_context = context

        def login(self, username, password):  # noqa: ANN001
            self.credentials = (username, password)

        def send_message(self, message, to_addrs):  # noqa: ANN001
            sent.append((message["To"], to_addrs))

    class ToolCallingModel(BaseChatModel):
        calls: int = 0

        @property
        def _llm_type(self) -> str:
            return "email-confirmation-test"

        def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ANN003
            _ = (tools, kwargs)
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
            assert messages
            _ = (stop, run_manager, kwargs)
            if self.calls == 0:
                message = AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "send_prepared_email",
                            "args": {
                                "draft_id": "DRAFT789",
                                "confirmation_code": code,
                            },
                            "id": "send-email",
                        }
                    ],
                )
            else:
                message = AIMessage(content="The email was not sent.")
            self.calls += 1
            return ChatResult(generations=[ChatGeneration(message=message)])

    monkeypatch.setattr(email_tools, "get_db", lambda: db)
    monkeypatch.setattr(email_tools, "get_settings", lambda: settings)
    monkeypatch.setattr(email_tools.smtplib, "SMTP", FakeSMTP)
    agent = build_graph(
        settings=settings,
        model=ToolCallingModel(),
        checkpointer=InMemorySaver(),
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": "Send the prepared draft now."}]},
        config={"configurable": {"thread_id": "mail-confirmation-test"}},
        context=AssistantContext(chat_id="tg:123"),
    )

    assert result["messages"][-1].content == "The email was not sent."
    assert sent == []
    with sqlite3.connect(db.path) as conn:
        status = conn.execute(
            "SELECT status FROM email_drafts WHERE id = 'DRAFT789'"
        ).fetchone()[0]
    assert status == "pending"


def test_bulk_smtp_hides_recipient_addresses_and_uses_starttls(tmp_path, monkeypatch) -> None:
    settings = _settings(tmp_path)
    captured = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):  # noqa: ANN001
            captured.append(
                {"connection": (host, port, timeout), "tls": False}
            )

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def ehlo(self):
            return None

        def starttls(self, context):  # noqa: ANN001
            captured[0]["tls"] = True
            captured[0]["tls_context"] = context

        def login(self, username, password):  # noqa: ANN001
            captured[0]["credentials"] = (username, password)

        def send_message(self, message, to_addrs):  # noqa: ANN001
            captured[0]["message"] = message
            captured[0]["recipients"] = to_addrs

    monkeypatch.setattr(email_tools.smtplib, "SMTP", FakeSMTP)
    email_tools._send_smtp(
        settings=settings,
        recipients=["alex@example.com", "sam@example.com"],
        subject="Hello",
        body="Message",
        bulk=True,
    )

    message = captured[0]["message"]
    assert captured[0]["tls"] is True
    assert captured[0]["recipients"] == ["alex@example.com", "sam@example.com"]
    assert message["To"] == "undisclosed-recipients:;"
    assert message["Bcc"] is None
    assert "reply to this email" in message.get_content()


def test_contact_tool_requires_explicit_consent_in_user_message(
    tmp_path, monkeypatch
) -> None:
    db = Database(tmp_path / "assistant.db")
    monkeypatch.setattr(email_tools, "get_db", lambda: db)
    tool = email_tools.add_email_contact.func

    result = tool(
        email="alex@example.com",
        consent_evidence="they explicitly opted in",
        runtime=_runtime("cli", "Add alex@example.com to the mailing list."),
    )
    assert "Contact not added" in result
    assert db.list_email_contacts() == []

    result = tool(
        email="alex@example.com",
        consent_evidence="they explicitly opted in",
        runtime=_runtime(
            "cli",
            "Add alex@example.com; they explicitly opted in through my signup form.",
        ),
    )
    assert "Added a***@example.com" in result
    assert len(db.list_email_contacts()) == 1

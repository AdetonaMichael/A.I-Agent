"""Consent-aware email drafting and SMTP delivery tools."""

from __future__ import annotations

import hashlib
import secrets
import smtplib
import ssl
import uuid
from datetime import timedelta
from email.headerregistry import Address
from email.message import EmailMessage

from langchain.tools import ToolRuntime, tool
from langchain_core.messages import HumanMessage

from ..config import Settings, get_settings
from ..context import AssistantContext
from ..db import get_db, utcnow
from ..messages import message_text

MAX_BULK_RECIPIENTS = 25
DRAFT_LIFETIME = timedelta(minutes=10)
MAX_SUBJECT_LENGTH = 255
MAX_BODY_LENGTH = 20_000
_BULK_FOOTER = (
    "\n\n---\nTo stop receiving future messages, reply to this email to request "
    "removal from the mailing list."
)


class EmailDeliveryError(RuntimeError):
    pass


def _chat_id(runtime: ToolRuntime[AssistantContext]) -> str:
    context = getattr(runtime, "context", None)
    return getattr(context, "chat_id", None) or "default"


def _latest_user_text(runtime: ToolRuntime[AssistantContext]) -> str:
    messages = runtime.state.get("messages", [])
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message_text(message).strip()
        if isinstance(message, dict) and message.get("role") in {"user", "human"}:
            return message_text(message.get("content", "")).strip()
    return ""


def _validate_email(address: str) -> str:
    cleaned = address.strip()
    if not cleaned or any(char.isspace() for char in cleaned):
        raise ValueError("Provide one valid email address.")
    try:
        parsed = Address(addr_spec=cleaned)
    except ValueError as exc:
        raise ValueError("Provide one valid email address.") from exc
    if not parsed.username or not parsed.domain:
        raise ValueError("Provide one valid email address.")
    return parsed.addr_spec


def _validate_content(subject: str, body: str) -> tuple[str, str]:
    subject = subject.strip()
    body = body.strip()
    if not subject or "\r" in subject or "\n" in subject:
        raise ValueError("Email subject must be a non-empty single line.")
    if len(subject) > MAX_SUBJECT_LENGTH:
        raise ValueError(f"Email subject must be at most {MAX_SUBJECT_LENGTH} characters.")
    if not body:
        raise ValueError("Email body must not be empty.")
    if len(body) > MAX_BODY_LENGTH:
        raise ValueError(f"Email body must be at most {MAX_BODY_LENGTH} characters.")
    return subject, body


def _mask_email(address: str) -> str:
    local, separator, domain = address.partition("@")
    if not separator:
        return "***"
    return f"{local[:1]}***@{domain}"


def _create_draft(
    *,
    kind: str,
    recipients: list[str],
    subject: str,
    body: str,
    runtime: ToolRuntime[AssistantContext],
) -> tuple[str, str]:
    draft_id = uuid.uuid4().hex[:12].upper()
    confirmation_code = secrets.token_hex(4).upper()
    created_at = utcnow()
    get_db().create_email_draft(
        draft_id=draft_id,
        chat_id=_chat_id(runtime),
        kind=kind,
        recipients=recipients,
        subject=subject,
        body=body,
        confirmation_hash=hashlib.sha256(confirmation_code.encode()).hexdigest(),
        created_at=created_at,
        expires_at=created_at + DRAFT_LIFETIME,
    )
    return draft_id, confirmation_code


def _smtp_settings(settings: Settings) -> tuple[str, str, str | None, str | None]:
    host = (settings.mail_smtp_host or "").strip()
    sender = (settings.mail_from_address or "").strip()
    username = (settings.mail_smtp_username or "").strip() or None
    password = (
        settings.mail_smtp_password.get_secret_value()
        if settings.mail_smtp_password
        else None
    )
    password = password or None

    if not host or not sender:
        raise EmailDeliveryError(
            "Email is not configured. Set MAIL_SMTP_HOST and MAIL_FROM_ADDRESS in .env."
        )
    if bool(username) != bool(password):
        raise EmailDeliveryError(
            "Set both MAIL_SMTP_USERNAME and MAIL_SMTP_PASSWORD, or leave both empty."
        )
    if "\r" in settings.mail_from_name or "\n" in settings.mail_from_name:
        raise EmailDeliveryError("MAIL_FROM_NAME must not contain line breaks.")
    try:
        sender = _validate_email(sender)
    except ValueError as exc:
        raise EmailDeliveryError("MAIL_FROM_ADDRESS must be a valid email address.") from exc
    return host, sender, username, password


def _send_smtp(
    *,
    settings: Settings,
    recipients: list[str],
    subject: str,
    body: str,
    bulk: bool,
) -> None:
    host, sender, username, password = _smtp_settings(settings)
    if not recipients or (bulk and len(recipients) > MAX_BULK_RECIPIENTS):
        raise EmailDeliveryError("Recipient count is outside the allowed range.")
    recipients = [_validate_email(address) for address in recipients]
    message = EmailMessage()
    sender_address = Address(addr_spec=sender)
    if settings.mail_from_name.strip():
        message["From"] = Address(
            display_name=settings.mail_from_name.strip(),
            username=sender_address.username,
            domain=sender_address.domain,
        )
    else:
        message["From"] = sender
    message["Reply-To"] = sender
    message["To"] = "undisclosed-recipients:;" if bulk else recipients[0]
    message["Subject"] = subject
    message.set_content(body + _BULK_FOOTER if bulk else body)

    context = ssl.create_default_context()
    try:
        if settings.mail_smtp_use_ssl:
            client_context = smtplib.SMTP_SSL(
                host,
                settings.mail_smtp_port,
                timeout=20,
                context=context,
            )
        else:
            client_context = smtplib.SMTP(host, settings.mail_smtp_port, timeout=20)
        with client_context as client:
            if not settings.mail_smtp_use_ssl:
                client.ehlo()
                client.starttls(context=context)
                client.ehlo()
            if username and password:
                client.login(username, password)
            client.send_message(message, to_addrs=recipients)
    except smtplib.SMTPAuthenticationError as exc:
        raise EmailDeliveryError(
            "SMTP authentication failed; check MAIL_SMTP_USERNAME and MAIL_SMTP_PASSWORD."
        ) from exc
    except (smtplib.SMTPException, OSError, ssl.SSLError) as exc:
        raise EmailDeliveryError(
            f"SMTP delivery failed ({type(exc).__name__}); check the server, port, TLS, "
            "and network settings."
        ) from exc


@tool
def add_email_contact(
    email: str,
    consent_evidence: str,
    runtime: ToolRuntime[AssistantContext],
    name: str = "",
) -> str:
    """Add or resubscribe a mailing-list contact after they explicitly opted in.

    Args:
        email: The contact's email address.
        consent_evidence: A brief record of how or when the contact opted in.
        name: Optional display name for managing the local contact list.
    """
    try:
        address = _validate_email(email)
    except ValueError as exc:
        return str(exc)
    evidence = consent_evidence.strip()
    if not evidence:
        return (
            "Contact not added: confirm the recipient explicitly opted in and provide "
            "brief consent evidence (for example, 'subscribed through my signup form')."
        )
    if len(evidence) > 500:
        return "Consent evidence must be 500 characters or fewer."
    if len(name) > 200 or "\r" in name or "\n" in name:
        return "Contact name must be 200 characters or fewer and contain no line breaks."
    user_text = _latest_user_text(runtime).casefold()
    if address.casefold() not in user_text or evidence.casefold() not in user_text:
        return (
            "Contact not added: ask the user to state the email address and explicitly "
            "confirm the person's opt-in; record a brief quote from that message as "
            "consent evidence."
        )

    get_db().add_email_contact(address, name.strip(), evidence)
    return f"Added {_mask_email(address)} to the opted-in email contacts."


@tool
def list_email_contacts(request: str = "") -> str:
    """List locally stored email contacts, showing masked addresses and subscription status.

    Args:
        request: Compatibility field; leave empty.
    """
    contacts = get_db().list_email_contacts(subscribed_only=False)
    if not contacts:
        return "No email contacts are stored."
    lines = []
    for contact in contacts:
        state = "opted in" if contact["subscribed"] else "unsubscribed"
        label = f"{contact['name']} — " if contact["name"] else ""
        lines.append(f"{label}{_mask_email(contact['email'])} ({state})")
    return "\n".join(lines)


@tool
def remove_email_contact(email: str) -> str:
    """Unsubscribe a contact so future bulk drafts will exclude them."""
    try:
        address = _validate_email(email)
    except ValueError as exc:
        return str(exc)
    if get_db().unsubscribe_email_contact(address):
        return f"Unsubscribed {_mask_email(address)} from future bulk email."
    return "No subscribed contact with that email address was found."


@tool
def forget_email_contact(email: str) -> str:
    """Permanently erase a contact and cancel any unsent drafts addressed to them."""
    try:
        address = _validate_email(email)
        deleted = get_db().forget_email_contact(address)
    except ValueError as exc:
        return f"Contact was not erased: {exc}"
    if deleted:
        return (
            f"Permanently erased {_mask_email(address)} and cancelled any unsent drafts "
            "that included them. Sent email cannot be recalled."
        )
    return "No stored contact with that email address was found."


@tool
def prepare_email(
    to: str,
    subject: str,
    body: str,
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """Prepare a one-recipient email for review; does not send it.

    Args:
        to: One recipient email address.
        subject: A single-line subject.
        body: Plain-text email body.
    """
    try:
        recipient = _validate_email(to)
        subject, body = _validate_content(subject, body)
    except ValueError as exc:
        return f"Email draft not created: {exc}"

    draft_id, code = _create_draft(
        kind="individual",
        recipients=[recipient],
        subject=subject,
        body=body,
        runtime=runtime,
    )
    return (
        f"Email draft {draft_id} is ready for review.\n"
        f"To: {recipient}\nSubject: {subject}\n\n{body}\n\n"
        f"It will expire in 10 minutes. To authorize sending, reply in a new message "
        f"with exactly: SEND {code}"
    )


@tool
def prepare_bulk_email(
    subject: str,
    body: str,
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """Prepare a bulk email preview for opted-in contacts; does not send it."""
    contacts = get_db().list_email_contacts()
    if not contacts:
        return "No opted-in contacts are available. Add contacts only after they consent."
    if len(contacts) > MAX_BULK_RECIPIENTS:
        return (
            f"This list has {len(contacts)} opted-in contacts, above the "
            f"{MAX_BULK_RECIPIENTS}-recipient limit per send. Use a consent-based "
            "mailing-list service for larger campaigns."
        )
    try:
        subject, body = _validate_content(subject, body)
    except ValueError as exc:
        return f"Bulk email draft not created: {exc}"

    draft_id, code = _create_draft(
        kind="bulk",
        recipients=[contact["email"] for contact in contacts],
        subject=subject,
        body=body,
        runtime=runtime,
    )
    preview = ", ".join(
        f"{contact['name']} ({_mask_email(contact['email'])})"
        if contact["name"]
        else _mask_email(contact["email"])
        for contact in contacts
    )
    return (
        f"Bulk email draft {draft_id} is ready for review.\n"
        f"Recipients: {len(contacts)} opted-in contact(s): {preview}\n"
        f"Subject: {subject}\n\n{body}{_BULK_FOOTER}\n\n"
        "This preview expires in 10 minutes. To authorize sending, reply in a "
        f"new message with exactly: SEND {code}"
    )


@tool
def send_prepared_email(
    draft_id: str,
    confirmation_code: str,
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """Send a prepared draft only after the user repeats its code in a new message.

    Args:
        draft_id: The draft ID shown in the preview.
        confirmation_code: The code in the preview; the current user message must
            contain exactly `SEND <confirmation_code>`.
    """
    code = confirmation_code.strip().upper()
    if not code or _latest_user_text(runtime) != f"SEND {code}":
        return (
            "Email not sent. Ask the user to review the preview, then reply in a new "
            "message with exactly `SEND <confirmation_code>`."
        )

    settings = get_settings()
    try:
        _smtp_settings(settings)
    except EmailDeliveryError as exc:
        return f"Email not sent: {exc}"

    try:
        draft = get_db().claim_email_draft(
            draft_id=draft_id,
            chat_id=_chat_id(runtime),
            confirmation_hash=hashlib.sha256(code.encode()).hexdigest(),
        )
    except ValueError as exc:
        return f"Email not sent: {exc}"

    recipients = draft["recipients"]
    try:
        _send_smtp(
            settings=settings,
            recipients=recipients,
            subject=draft["subject"],
            body=draft["body"],
            bulk=draft["kind"] == "bulk",
        )
    except EmailDeliveryError as exc:
        get_db().finish_email_draft(draft_id, sent=False)
        return (
            f"Email delivery failed: {exc} The draft is closed to prevent duplicate "
            "delivery; check the mail settings and prepare a new draft before retrying."
        )
    else:
        get_db().finish_email_draft(draft_id, sent=True)

    return f"Email sent successfully to {len(recipients)} recipient(s)."


@tool
def cancel_email_draft(
    draft_id: str,
    runtime: ToolRuntime[AssistantContext],
) -> str:
    """Cancel an unsent email draft belonging to this conversation."""
    if get_db().cancel_email_draft(draft_id, _chat_id(runtime)):
        return f"Cancelled email draft {draft_id}."
    return "No pending email draft with that ID was found for this conversation."


__all__ = [
    "MAX_BULK_RECIPIENTS",
    "add_email_contact",
    "cancel_email_draft",
    "list_email_contacts",
    "forget_email_contact",
    "prepare_bulk_email",
    "prepare_email",
    "remove_email_contact",
    "send_prepared_email",
]

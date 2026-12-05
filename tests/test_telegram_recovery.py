from __future__ import annotations

import asyncio
from types import SimpleNamespace

from assistant.interfaces import telegram_bot
from assistant.interfaces.telegram_bot import _is_context_overflow


def test_context_overflow_detection() -> None:
    class TooLarge(Exception):
        status_code = 413

    assert _is_context_overflow(TooLarge("anything"))
    assert _is_context_overflow(
        RuntimeError(
            "Error code: 413 - Request too large for model `openai/gpt-oss-20b` "
            "on tokens per minute (TPM): Limit 8000"
        )
    )
    assert _is_context_overflow(RuntimeError("context_length_exceeded"))
    assert not _is_context_overflow(RuntimeError("connection reset by peer"))
    assert not _is_context_overflow(TimeoutError("timed out"))


def test_telegram_recovers_from_oversized_conversation(monkeypatch) -> None:
    class TooLarge(Exception):
        status_code = 413

    replies: list[str] = []
    resets: list[tuple[str, dict]] = []
    calls = {"count": 0}

    class FakeMessage:
        text = "hello"

        async def reply_text(self, text: str) -> None:
            replies.append(text)

    update = SimpleNamespace(
        effective_message=FakeMessage(),
        effective_user=SimpleNamespace(id=123),
        effective_chat=SimpleNamespace(id=123),
    )

    class FakeBot:
        async def send_chat_action(self, **_kwargs) -> None:
            return None

    application = SimpleNamespace(bot_data={"agent": object()}, bot=FakeBot())
    context = SimpleNamespace(application=application, bot=application.bot)

    async def fake_turn(*_args, **_kwargs) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise TooLarge("Request too large")
        return "recovered answer"

    class FakeDB:
        def get_conversation_thread(self, key: str, **kwargs) -> str:
            resets.append((key, kwargs))
            return "new-thread"

    monkeypatch.setattr(telegram_bot, "_allowed", lambda _user_id: True)
    monkeypatch.setattr(telegram_bot, "_run_text_turn", fake_turn)
    monkeypatch.setattr(telegram_bot, "get_db", lambda: FakeDB())

    asyncio.run(telegram_bot.handle_text(update, context))

    assert calls["count"] == 2
    assert resets == [("telegram:123", {"reset": True})]
    assert "started a fresh one" in replies[-1]
    assert "recovered answer" in replies[-1]


def test_telegram_voice_recovers_from_oversized_conversation(monkeypatch) -> None:
    class TooLarge(Exception):
        status_code = 413

    replies: list[str] = []
    resets: list[tuple[str, dict]] = []
    calls = {"count": 0}

    class FakeMessage:
        voice = SimpleNamespace(duration=3, file_size=1024, file_id="voice-1")

        async def reply_text(self, text: str) -> None:
            replies.append(text)

    update = SimpleNamespace(
        effective_message=FakeMessage(),
        effective_user=SimpleNamespace(id=123),
        effective_chat=SimpleNamespace(id=123),
    )

    class FakeFile:
        async def download_as_bytearray(self) -> bytearray:
            return bytearray(b"audio")

    class FakeRecognizer:
        async def transcribe_encoded_audio(self, _audio: bytes) -> str:
            return "hello from voice"

    class FakeBot:
        async def send_chat_action(self, **_kwargs) -> None:
            return None

        async def get_file(self, _file_id: str) -> FakeFile:
            return FakeFile()

    application = SimpleNamespace(bot_data={"agent": object()}, bot=FakeBot())
    context = SimpleNamespace(application=application, bot=application.bot)

    async def fake_recognizer(_application):
        return FakeRecognizer()

    async def fake_voice_turn(*_args, **_kwargs) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            raise TooLarge("Request too large")
        return "voice answer"

    class FakeDB:
        def get_conversation_thread(self, key: str, **kwargs) -> str:
            resets.append((key, kwargs))
            return "new-thread"

    monkeypatch.setattr(telegram_bot, "_allowed", lambda _user_id: True)
    monkeypatch.setattr(telegram_bot, "_recognizer", fake_recognizer)
    monkeypatch.setattr(telegram_bot, "_run_voice_turn", fake_voice_turn)
    monkeypatch.setattr(telegram_bot, "get_db", lambda: FakeDB())
    monkeypatch.setattr(
        telegram_bot,
        "get_settings",
        lambda: SimpleNamespace(telegram_voice_replies_enabled=False),
    )

    asyncio.run(telegram_bot.handle_voice(update, context))

    assert calls["count"] == 2
    assert resets == [("telegram:123", {"reset": True})]
    assert "started a fresh one" in replies[-1]
    assert "voice answer" in replies[-1]


def test_telegram_reports_normal_errors_without_resetting(monkeypatch) -> None:
    replies: list[str] = []
    resets: list[tuple[str, dict]] = []

    class FakeMessage:
        text = "hello"

        async def reply_text(self, text: str) -> None:
            replies.append(text)

    update = SimpleNamespace(
        effective_message=FakeMessage(),
        effective_user=SimpleNamespace(id=123),
        effective_chat=SimpleNamespace(id=123),
    )

    class FakeBot:
        async def send_chat_action(self, **_kwargs) -> None:
            return None

    application = SimpleNamespace(bot_data={"agent": object()}, bot=FakeBot())
    context = SimpleNamespace(application=application, bot=application.bot)

    async def failing_turn(*_args, **_kwargs) -> str:
        raise RuntimeError("network down")

    class FakeDB:
        def get_conversation_thread(self, key: str, **kwargs) -> str:
            resets.append((key, kwargs))
            return "thread"

    monkeypatch.setattr(telegram_bot, "_allowed", lambda _user_id: True)
    monkeypatch.setattr(telegram_bot, "_run_text_turn", failing_turn)
    monkeypatch.setattr(telegram_bot, "get_db", lambda: FakeDB())

    asyncio.run(telegram_bot.handle_text(update, context))

    assert resets == []
    assert "Something went wrong" in replies[-1]
    assert "network down" in replies[-1]

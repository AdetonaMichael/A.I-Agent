from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessageChunk

from assistant.config import Settings
from assistant.db import Database
from assistant.voice import VoiceModelError
from assistant.voice.output import encode_ogg_opus
from assistant.voice.stt import WhisperRecognizer
from assistant.voice.tts import AudioPayload
from assistant.interfaces import telegram_bot


class FakeAgent:
    def __init__(self) -> None:
        self.user_texts: list[str] = []
        self.thread_ids: list[str] = []

    async def astream(self, state, **kwargs):  # noqa: ANN001, ANN003
        self.user_texts.append(state["messages"][0]["content"])
        self.thread_ids.append(kwargs["config"]["configurable"]["thread_id"])
        yield AIMessageChunk(content="Hello from "), {}
        yield AIMessageChunk(content="the agent."), {}


class FakeMessage:
    def __init__(self) -> None:
        self.voice = SimpleNamespace(duration=2, file_size=20, file_id="voice-id")
        self.text: str | None = None
        self.replies: list[str] = []
        self.voice_replies: list[dict] = []

    async def reply_text(self, text: str) -> None:
        self.replies.append(text)

    async def reply_voice(self, **kwargs) -> None:  # noqa: ANN003
        self.voice_replies.append(kwargs)


class FakeBot:
    async def send_chat_action(self, **kwargs) -> None:  # noqa: ANN003
        pass

    async def get_file(self, _file_id: str):
        return SimpleNamespace(
            download_as_bytearray=lambda: asyncio.sleep(0, result=bytearray(b"voice-data"))
        )


class FakeContext:
    def __init__(self, *, agent: FakeAgent) -> None:
        self.application = SimpleNamespace(bot_data={"agent": agent})
        self.bot = FakeBot()


class FakeRecognizer:
    async def transcribe_encoded_audio(self, _audio: bytes) -> str:
        return "question from voice"


class FakeSynthesizer:
    async def synthesize(self, _text: str) -> AudioPayload:
        return AudioPayload(pcm=b"\0\0" * 100, sample_rate=16_000, channels=1)


def test_ogg_opus_encoder_creates_a_decodable_voice_note() -> None:
    av = pytest.importorskip("av")
    payload = AudioPayload(
        pcm=b"\0\0" * 2205,
        sample_rate=22_050,
        channels=1,
    )

    encoded = encode_ogg_opus(payload)

    assert encoded.startswith(b"OggS")
    with av.open(io.BytesIO(encoded)) as container:
        assert any(container.decode(audio=0))


def test_encoded_telegram_audio_is_resampled_and_transcribed() -> None:
    pytest.importorskip("av")
    from assistant.voice.output import encode_ogg_opus

    class FakeWhisper:
        def transcribe(self, audio, **_kwargs):  # noqa: ANN001, ANN003
            assert audio.size > 0
            return iter([SimpleNamespace(text=" decoded speech")]), None

    recognizer = object.__new__(WhisperRecognizer)
    recognizer._model = FakeWhisper()
    recognizer._language = "en"
    ogg = encode_ogg_opus(
        AudioPayload(pcm=b"\0\0" * 1600, sample_rate=16_000, channels=1)
    )

    assert asyncio.run(recognizer.transcribe_encoded_audio(ogg)) == "decoded speech"


@pytest.mark.parametrize("voice_replies_enabled", [True, False])
def test_telegram_voice_handler_reuses_agent_and_falls_back_to_text(
    monkeypatch,
    voice_replies_enabled: bool,
) -> None:
    agent = FakeAgent()
    context = FakeContext(agent=agent)
    message = FakeMessage()
    update = SimpleNamespace(
        effective_message=message,
        effective_user=SimpleNamespace(id=7),
        effective_chat=SimpleNamespace(id=42),
    )
    settings = Settings(
        _env_file=None,
        telegram_voice_replies_enabled=voice_replies_enabled,
        telegram_allowed_user_ids="7",
    )
    monkeypatch.setattr(telegram_bot, "get_settings", lambda: settings)
    monkeypatch.setattr(telegram_bot, "_thread", lambda *_args: "tg:42")

    async def recognizer(_application):
        return FakeRecognizer()

    async def synthesizer(_application):
        return FakeSynthesizer()

    monkeypatch.setattr(telegram_bot, "_recognizer", recognizer)
    monkeypatch.setattr(telegram_bot, "_synthesizer", synthesizer)
    monkeypatch.setattr(telegram_bot, "encode_ogg_opus", lambda _payload: b"OggSresponse")

    asyncio.run(telegram_bot.handle_voice(update, context))

    assert agent.user_texts == ["question from voice"]
    assert agent.thread_ids == ["tg:42"]
    assert message.replies == ["Hello from the agent."]
    assert len(message.voice_replies) == int(voice_replies_enabled)


def test_telegram_stt_failure_does_not_invoke_agent(monkeypatch) -> None:
    agent = FakeAgent()
    context = FakeContext(agent=agent)
    message = FakeMessage()
    update = SimpleNamespace(
        effective_message=message,
        effective_user=SimpleNamespace(id=7),
        effective_chat=SimpleNamespace(id=42),
    )
    monkeypatch.setattr(
        telegram_bot,
        "get_settings",
        lambda: Settings(_env_file=None, telegram_allowed_user_ids="7"),
    )

    async def recognizer(_application):
        raise VoiceModelError("model unavailable")

    monkeypatch.setattr(telegram_bot, "_recognizer", recognizer)

    asyncio.run(telegram_bot.handle_voice(update, context))

    assert agent.user_texts == []
    assert len(message.replies) == 1
    assert "model unavailable" in message.replies[0]


def test_telegram_thread_is_shared_and_persisted(tmp_path, monkeypatch) -> None:
    db = Database(tmp_path / "assistant.db")
    monkeypatch.setattr(telegram_bot, "get_db", lambda: db)

    original = telegram_bot._thread(42)

    assert original == "tg:42"
    assert telegram_bot._thread(42) == original
    db.get_conversation_thread("telegram:42", reset=True)
    assert telegram_bot._thread(42) != original
    assert Database(tmp_path / "assistant.db").get_conversation_thread(
        "telegram:42"
    ) == telegram_bot._thread(42)


def test_text_message_is_processed_while_voice_transcription_is_running(
    monkeypatch,
) -> None:
    agent = FakeAgent()
    context = FakeContext(agent=agent)
    voice_message = FakeMessage()
    voice_update = SimpleNamespace(
        effective_message=voice_message,
        effective_user=SimpleNamespace(id=7),
        effective_chat=SimpleNamespace(id=42),
    )
    text_message = FakeMessage()
    text_message.text = "text question"
    text_update = SimpleNamespace(
        effective_message=text_message,
        effective_user=SimpleNamespace(id=7),
        effective_chat=SimpleNamespace(id=42),
    )
    settings = Settings(
        _env_file=None,
        telegram_voice_replies_enabled=False,
        telegram_allowed_user_ids="7",
    )
    monkeypatch.setattr(telegram_bot, "get_settings", lambda: settings)
    monkeypatch.setattr(telegram_bot, "_thread", lambda *_args: "tg:42")
    transcription_started = asyncio.Event()
    finish_transcription = asyncio.Event()

    class DelayedRecognizer:
        async def transcribe_encoded_audio(self, _audio: bytes) -> str:
            transcription_started.set()
            await finish_transcription.wait()
            return "question from voice"

    async def recognizer(_application):
        return DelayedRecognizer()

    monkeypatch.setattr(telegram_bot, "_recognizer", recognizer)

    async def exercise() -> None:
        voice_task = asyncio.create_task(telegram_bot.handle_voice(voice_update, context))
        await transcription_started.wait()
        await asyncio.wait_for(telegram_bot.handle_text(text_update, context), timeout=1)
        finish_transcription.set()
        await voice_task

    asyncio.run(exercise())

    assert agent.user_texts == ["text question", "question from voice"]
    assert text_message.replies == ["Hello from the agent."]
    assert voice_message.replies == ["Hello from the agent."]

from __future__ import annotations

import asyncio
import io
import logging
import signal
import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from telegram import InputFile, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ..config import get_settings
from ..conversation import ConversationManager
from ..db import get_db, init_db
from ..graph import build_graph
from ..locking import AlreadyRunning, InstanceLock
from ..mcp import load_mcp_tools_safe
from ..observability import configure_logging, install_exception_hooks
from ..reminders import ReminderRunner
from ..tools.browser import close_browser_sessions
from ..voice import VoiceError
from ..voice.normalizer import SpeechTextNormalizer
from ..voice.output import combine_audio_payloads, encode_ogg_opus
from ..voice.stt import WhisperRecognizer
from ..voice.tts import PiperSynthesizer

MAX_MESSAGE = 4000
MAX_VOICE_FILE_SIZE = 20 * 1024 * 1024
MAX_VOICE_DURATION_SECONDS = 120
logger = logging.getLogger(__name__)
HELP = (
    "I'm your personal assistant.\n\n"
    "/new - start a fresh conversation\n"
    "/id - show your Telegram user id\n"
    "/help - this message\n\n"
    "Send a text message or voice note to talk. I can search the web, remember "
    "things, write files and set reminders."
)


def _allowed(user_id: int) -> bool:
    allowed = get_settings().allowed_telegram_ids
    return not allowed or user_id in allowed


def _thread(chat_id: int) -> str:
    return get_db().get_conversation_thread(
        f"telegram:{chat_id}",
        initial_thread_id=f"tg:{chat_id}",
    )


@asynccontextmanager
async def _typing_action(bot, chat_id: int) -> AsyncGenerator[None, None]:  # noqa: ANN001
    async def keep_typing() -> None:
        while True:
            try:
                await bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
            except TelegramError:
                logger.warning("Could not send Telegram typing status", exc_info=True)
                return
            await asyncio.sleep(4)

    task = asyncio.create_task(keep_typing())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def _chat_lock(application: Application, chat_id: int) -> asyncio.Lock:
    locks = application.bot_data.setdefault("chat_locks", {})
    if chat_id not in locks:
        locks[chat_id] = asyncio.Lock()
    return locks[chat_id]


async def _recognizer(application: Application) -> WhisperRecognizer:
    lock = application.bot_data.setdefault("voice_stt_load_lock", asyncio.Lock())
    async with lock:
        recognizer = application.bot_data.get("voice_stt")
        if recognizer is None:
            recognizer = await asyncio.to_thread(WhisperRecognizer, get_settings())
            application.bot_data["voice_stt"] = recognizer
        return recognizer


async def _synthesizer(application: Application) -> PiperSynthesizer:
    lock = application.bot_data.setdefault("voice_tts_load_lock", asyncio.Lock())
    async with lock:
        synthesizer = application.bot_data.get("voice_tts")
        if synthesizer is None:
            synthesizer = await asyncio.to_thread(PiperSynthesizer, get_settings())
            application.bot_data["voice_tts"] = synthesizer
        return synthesizer


def _split(text: str, size: int = MAX_MESSAGE) -> list[str]:
    parts: list[str] = []
    while text:
        if len(text) <= size:
            parts.append(text)
            break
        cut = text.rfind("\n", 0, size)
        if cut < size // 2:
            cut = text.rfind(" ", 0, size)
        if cut < size // 2:
            cut = size
        parts.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return parts or [""]


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.effective_user or not _allowed(update.effective_user.id):
        await update.message.reply_text("Sorry, you are not authorised to use this bot.")
        return
    await update.message.reply_text(HELP)


async def cmd_new(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    async with _chat_lock(context.application, chat_id):
        get_db().get_conversation_thread(f"telegram:{chat_id}", reset=True)
    await update.message.reply_text("Started a new conversation.")


async def cmd_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    await update.message.reply_text(f"Your Telegram user id is {user.id}.")


async def _run_text_turn(agent, application, chat_id: int, text: str) -> str:  # noqa: ANN001
    settings = get_settings()
    manager = ConversationManager(
        agent,
        thread_id=_thread(chat_id),
        chat_id=f"tg:{chat_id}",
        interface="telegram",
        primary_model=settings.describe_model(),
        timeout_seconds=settings.turn_timeout_seconds,
    )
    async with _chat_lock(application, chat_id):
        async for _ in manager.astream(text):
            pass
    return manager.last_response or "(no response)"


def _is_context_overflow(exc: Exception) -> bool:
    """True when the request itself is too large for the model's limit."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 413:
        return True

    text = f"{type(exc).__name__}: {exc}".lower()
    needles = (
        "request too large",
        "context_length_exceeded",
        "maximum context length",
        "too many tokens",
        "reduce your message size",
    )
    return any(needle in text for needle in needles)


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    user = update.effective_user
    if not message or not message.text or not user:
        return
    if not _allowed(user.id):
        await message.reply_text("Sorry, you are not authorised to use this bot.")
        return

    chat_id = update.effective_chat.id
    agent = context.application.bot_data["agent"]

    try:
        async with _typing_action(context.bot, chat_id):
            reply = await _run_text_turn(agent, context.application, chat_id, message.text)
    except Exception as exc:
        logger.exception("Telegram text handler failed")
        if not _is_context_overflow(exc):
            reply = f"Something went wrong: {type(exc).__name__}: {exc}"
        else:
            # The saved conversation is larger than the provider allows, so
            # retrying it can never succeed. Start a clean thread and try once.
            get_db().get_conversation_thread(f"telegram:{chat_id}", reset=True)
            try:
                async with _typing_action(context.bot, chat_id):
                    reply = await _run_text_turn(
                        agent, context.application, chat_id, message.text
                    )
                reply = (
                    "The previous conversation hit the model's size limit, so I "
                    "started a fresh one.\n\n" + reply
                )
            except Exception as retry_exc:
                logger.exception("Telegram retry after conversation reset failed")
                reply = (
                    "Something went wrong and I couldn't recover automatically: "
                    f"{type(retry_exc).__name__}: {retry_exc}\n"
                    "Send /new and try again."
                )

    for part in _split(reply):
        await message.reply_text(part)


async def _run_voice_turn(
    agent,
    application,
    chat_id: int,
    transcript: str,
    normalizer,
    speech_parts: list[str],
) -> str:
    settings = get_settings()
    async with _chat_lock(application, chat_id):
        manager = ConversationManager(
            agent,
            thread_id=_thread(chat_id),
            chat_id=f"tg:{chat_id}",
            interface="telegram_voice",
            primary_model=settings.describe_model(),
            timeout_seconds=settings.turn_timeout_seconds,
        )
        async for chunk in manager.astream(transcript):
            if normalizer is not None:
                speech_parts.extend(normalizer.feed(chunk))
        if normalizer is not None:
            speech_parts.extend(normalizer.finish())
    return manager.last_response or "(no response)"


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.effective_message
    user = update.effective_user
    voice = message.voice if message else None
    if not message or not voice or not user:
        return
    if not _allowed(user.id):
        await message.reply_text("Sorry, you are not authorised to use this bot.")
        return
    if voice.duration > MAX_VOICE_DURATION_SECONDS:
        await message.reply_text(
            f"Voice notes must be {MAX_VOICE_DURATION_SECONDS} seconds or shorter."
        )
        return
    if voice.file_size is not None and voice.file_size > MAX_VOICE_FILE_SIZE:
        await message.reply_text("That voice note is too large to process (20 MB maximum).")
        return

    chat_id = update.effective_chat.id
    settings = get_settings()
    async with _typing_action(context.bot, chat_id):
        try:
            telegram_file = await context.bot.get_file(voice.file_id)
            encoded_audio = bytes(await telegram_file.download_as_bytearray())
            if len(encoded_audio) > MAX_VOICE_FILE_SIZE:
                await message.reply_text("That voice note is too large to process (20 MB maximum).")
                return
            recognizer = await _recognizer(context.application)
            stt_lock = context.application.bot_data.setdefault(
                "voice_stt_inference_lock",
                asyncio.Lock(),
            )
            async with stt_lock:
                transcript = await recognizer.transcribe_encoded_audio(encoded_audio)
        except VoiceError as exc:
            await message.reply_text(f"Voice input is unavailable: {exc}")
            return
        except Exception as exc:
            logger.exception("Could not transcribe Telegram voice note")
            await message.reply_text(
                f"I couldn't process that voice note: {exc}. "
                "Send an OGG/Opus voice note and try again."
            )
            return

        if not transcript:
            await message.reply_text(
                "I couldn't recognize speech in that voice note. Please try again."
            )
            return

        agent = context.application.bot_data["agent"]
        normalizer = (
            SpeechTextNormalizer() if settings.telegram_voice_replies_enabled else None
        )
        speech_parts: list[str] = []
        try:
            reply = await _run_voice_turn(
                agent,
                context.application,
                chat_id,
                transcript,
                normalizer,
                speech_parts,
            )
        except Exception as exc:
            logger.exception("Could not generate Telegram voice-note response")
            if not _is_context_overflow(exc):
                await message.reply_text(
                    f"Something went wrong: {type(exc).__name__}: {exc}"
                )
                return
            # The saved conversation is larger than the provider allows, so a
            # retry against the same thread can never succeed.
            get_db().get_conversation_thread(f"telegram:{chat_id}", reset=True)
            speech_parts.clear()
            if normalizer is not None:
                normalizer = SpeechTextNormalizer()
            try:
                reply = await _run_voice_turn(
                    agent,
                    context.application,
                    chat_id,
                    transcript,
                    normalizer,
                    speech_parts,
                )
            except Exception as retry_exc:
                logger.exception("Telegram voice retry after conversation reset failed")
                await message.reply_text(
                    "Something went wrong and I couldn't recover automatically: "
                    f"{type(retry_exc).__name__}: {retry_exc}\n"
                    "Send /new and try again."
                )
                return
            reply = (
                "The previous conversation hit the model's size limit, so I "
                "started a fresh one.\n\n" + reply
            )

        for part in _split(reply):
            await message.reply_text(part)

        if not settings.telegram_voice_replies_enabled or not speech_parts:
            return

        try:
            synthesizer = await _synthesizer(context.application)
            synthesis_lock = context.application.bot_data.setdefault(
                "voice_tts_synthesis_lock",
                asyncio.Lock(),
            )
            payloads = []
            for speech_part in speech_parts:
                async with synthesis_lock:
                    payload = await synthesizer.synthesize(speech_part)
                if payload is not None:
                    payloads.append(payload)
            combined = combine_audio_payloads(payloads)
            if combined is None:
                await message.reply_text(
                    "Voice reply unavailable: the speech engine returned no audio."
                )
                return
            ogg_audio = await asyncio.to_thread(encode_ogg_opus, combined)
            await message.reply_voice(
                voice=InputFile(io.BytesIO(ogg_audio), filename="response.ogg")
            )
        except VoiceError as exc:
            logger.warning("Telegram voice reply unavailable: %s", exc)
            await message.reply_text(f"Voice reply unavailable: {exc}")
        except Exception as exc:
            logger.exception("Could not synthesize or send Telegram voice-note reply")
            await message.reply_text(
                f"Voice reply unavailable ({type(exc).__name__}); "
                "the text reply above is complete."
            )


def _sender(application: Application):
    async def send(chat_id: str, text: str) -> None:
        target = int(chat_id.split(":", 1)[1]) if chat_id.startswith("tg:") else int(chat_id)
        for part in _split(text):
            await application.bot.send_message(chat_id=target, text=part)

    return send


async def _run() -> None:
    settings = get_settings()
    if not settings.telegram_bot_token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set in .env")

    settings.ensure_dirs()
    init_db(settings.memory_db)

    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
        mcp_tools, _mcp_error = await load_mcp_tools_safe(settings)
        try:
            agent = build_graph(
                settings=settings,
                checkpointer=saver,
                extra_tools=mcp_tools,
            )
        except ValueError as exc:
            raise SystemExit(
                f"Configuration error: {exc}\n"
                "Copy .env.example to .env and add a free API key."
            ) from exc

        application = (
            Application.builder()
            .token(settings.telegram_bot_token)
            .concurrent_updates(True)
            .build()
        )
        application.bot_data["agent"] = agent

        application.add_handler(CommandHandler(["start", "help"], cmd_start))
        application.add_handler(CommandHandler("new", cmd_new))
        application.add_handler(CommandHandler("id", cmd_id))
        application.add_handler(MessageHandler(filters.VOICE, handle_voice))
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))

        await application.initialize()
        await application.start()
        await application.updater.start_polling(allowed_updates=Update.ALL_TYPES)

        runner = ReminderRunner(get_db(), _sender(application))
        runner.start()
        print("Telegram bot running. Press Ctrl+C to stop.", flush=True)

        stop = asyncio.Event()
        if sys.platform != "win32":
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, stop.set)
        try:
            await stop.wait()
        finally:
            await runner.stop()
            await application.updater.stop()
            await application.stop()
            await application.shutdown()
            await asyncio.to_thread(close_browser_sessions)


def main() -> None:
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

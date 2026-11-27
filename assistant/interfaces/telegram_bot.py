from __future__ import annotations

import asyncio
import signal
import sys
import uuid

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from ..config import get_settings
from ..context import AssistantContext
from ..db import get_db, init_db
from ..graph import build_graph
from ..messages import message_text
from ..reminders import ReminderRunner

MAX_MESSAGE = 4000
HELP = (
    "I'm your personal assistant.\n\n"
    "/new - start a fresh conversation\n"
    "/id - show your Telegram user id\n"
    "/help - this message\n\n"
    "Just send me a message to talk. I can search the web, remember things, "
    "write files and set reminders."
)


def _allowed(user_id: int) -> bool:
    allowed = get_settings().allowed_telegram_ids
    return not allowed or user_id in allowed


def _thread(context: ContextTypes.DEFAULT_TYPE, chat_id: int) -> str:
    thread = context.user_data.get("thread_id")
    if not thread:
        thread = f"tg:{chat_id}"
        context.user_data["thread_id"] = thread
    return thread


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
    context.user_data["thread_id"] = f"tg:{chat_id}:{uuid.uuid4().hex[:8]}"
    await update.message.reply_text("Started a new conversation.")


async def cmd_id(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    await update.message.reply_text(f"Your Telegram user id is {user.id}.")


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

    await context.bot.send_chat_action(chat_id=chat_id, action=ChatAction.TYPING)
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": message.text}]},
            config={"configurable": {"thread_id": _thread(context, chat_id)}},
            context=AssistantContext(chat_id=f"tg:{chat_id}"),
        )
        reply = message_text(result["messages"][-1]) or "(no response)"
    except Exception as exc:
        reply = f"Something went wrong: {type(exc).__name__}: {exc}"

    for part in _split(reply):
        await message.reply_text(part)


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
        try:
            agent = build_graph(settings=settings, checkpointer=saver)
        except ValueError as exc:
            raise SystemExit(
                f"Configuration error: {exc}\n"
                "Copy .env.example to .env and add a free API key."
            ) from exc

        application = (
            Application.builder().token(settings.telegram_bot_token).build()
        )
        application.bot_data["agent"] = agent

        application.add_handler(CommandHandler(["start", "help"], cmd_start))
        application.add_handler(CommandHandler("new", cmd_new))
        application.add_handler(CommandHandler("id", cmd_id))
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


def main() -> None:
    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

from __future__ import annotations

import asyncio
import threading

from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console

from ..config import get_settings
from ..conversation import ConversationManager
from ..db import get_db, init_db
from ..graph import build_graph
from ..mcp import load_mcp_tools_safe
from ..rendering import TerminalRenderer
from ..tools.browser import close_browser_sessions

BANNER = """[bold cyan]{app}[/]
Model: [green]{model}[/]
Commands: [yellow]/new[/] new conversation, [yellow]/memories[/] show notes,
          [yellow]/help[/], [yellow]/exit[/]
"""


def _start_reminder_thread(console: Console, stop: threading.Event) -> None:
    db = get_db()

    def loop() -> None:
        while not stop.wait(15):
            try:
                for reminder in db.due_reminders():
                    if reminder["chat_id"] != "cli":
                        continue
                    console.print(f"\n[bold yellow]Reminder:[/] {reminder['text']}")
                    db.mark_reminder_sent(reminder["id"])
            except Exception:
                pass

    threading.Thread(target=loop, daemon=True, name="reminders").start()


def main() -> None:
    settings = get_settings()
    settings.ensure_dirs()
    init_db(settings.memory_db)

    console = Console()
    console.print(BANNER.format(app=settings.app_name, model=settings.describe_model()))

    stop = threading.Event()
    _start_reminder_thread(console, stop)

    with SqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
        mcp_tools, mcp_error = asyncio.run(load_mcp_tools_safe(settings))
        if mcp_error:
            console.print(
                f"[yellow]Warning:[/] Acceding Titans tools are unavailable "
                f"({mcp_error})."
            )
        try:
            agent = build_graph(
                settings=settings,
                checkpointer=saver,
                extra_tools=mcp_tools,
            )
        except ValueError as exc:
            console.print(f"[red]Configuration error:[/] {exc}")
            console.print("[dim]Copy .env.example to .env and add a free API key.[/]")
            return

        while True:
            try:
                text = console.input("[bold cyan]you > [/]").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not text:
                continue
            if text in {"/exit", "/quit"}:
                break
            if text == "/help":
                console.print(BANNER.format(app=settings.app_name, model=settings.describe_model()))
                continue
            if text == "/new":
                get_db().get_conversation_thread("local-cli", reset=True)
                console.print("[dim]Started a new conversation.[/]")
                continue
            if text == "/memories":
                rows = get_db().recall()
                if not rows:
                    console.print("[dim]No memories yet.[/]")
                for row in rows:
                    console.print(f"- [bold]{row['key']}[/]: {row['value']}")
                continue

            renderer = TerminalRenderer(console)
            renderer.start()
            try:
                manager = ConversationManager(
                    agent,
                    thread_id=get_db().get_conversation_thread("local-cli"),
                    chat_id="cli",
                )
                for piece in manager.stream(text):
                    renderer.feed(piece)
                renderer.finish()
            except KeyboardInterrupt:
                renderer.finish()
                console.print("[dim]interrupted[/]")
            except Exception as exc:
                renderer.finish()
                console.print(f"[red]error:[/] {type(exc).__name__}: {exc}")

    close_browser_sessions()
    stop.set()
    console.print("[dim]bye[/]")


if __name__ == "__main__":
    main()

from __future__ import annotations

import threading
import uuid

from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console
from rich.markdown import Markdown

from ..config import get_settings
from ..context import AssistantContext
from ..db import get_db, init_db
from ..graph import build_graph
from ..messages import message_text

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
        try:
            agent = build_graph(settings=settings, checkpointer=saver)
        except ValueError as exc:
            console.print(f"[red]Configuration error:[/] {exc}")
            console.print("[dim]Copy .env.example to .env and add a free API key.[/]")
            return

        thread_id = f"cli-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}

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
                thread_id = f"cli-{uuid.uuid4().hex[:8]}"
                config = {"configurable": {"thread_id": thread_id}}
                console.print("[dim]Started a new conversation.[/]")
                continue
            if text == "/memories":
                rows = get_db().recall()
                if not rows:
                    console.print("[dim]No memories yet.[/]")
                for row in rows:
                    console.print(f"- [bold]{row['key']}[/]: {row['value']}")
                continue

            console.print("[bold green]assistant >[/] ", end="")
            try:
                stream = agent.stream(
                    {"messages": [{"role": "user", "content": text}]},
                    config=config,
                    context=AssistantContext(chat_id="cli"),
                    stream_mode="messages",
                )
                printed = False
                for chunk, _meta in stream:
                    if isinstance(chunk, AIMessageChunk):
                        piece = message_text(chunk)
                        if piece:
                            console.print(piece, end="", markup=False, highlight=False)
                            printed = True
                console.print()
                if not printed:
                    console.print("[dim](no text response)[/]")
            except KeyboardInterrupt:
                console.print("\n[dim]interrupted[/]")
            except Exception as exc:
                console.print(f"\n[red]error:[/] {type(exc).__name__}: {exc}")

    stop.set()
    console.print("[dim]bye[/]")


if __name__ == "__main__":
    main()

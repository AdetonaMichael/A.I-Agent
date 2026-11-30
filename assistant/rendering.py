from __future__ import annotations

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown


class TerminalRenderer:
    """Render the original assistant response as live Markdown in the terminal."""

    def __init__(self, console: Console, prefix: str = "[bold green]assistant >[/] ") -> None:
        self._console = console
        self._prefix = prefix
        self._parts: list[str] = []
        self._live: Live | None = None

    def start(self) -> None:
        self._parts.clear()
        self._console.print(self._prefix, end="")
        self._live = Live(
            Markdown(""),
            console=self._console,
            refresh_per_second=20,
            transient=False,
            vertical_overflow="visible",
        )
        self._live.start()

    def feed(self, original_chunk: str) -> None:
        self._parts.append(original_chunk)
        if self._live is not None:
            self._live.update(Markdown("".join(self._parts), code_theme="monokai"))

    def finish(self) -> None:
        if self._live is not None:
            self._live.stop()
            self._live = None
        if self._parts:
            self._console.print()
        else:
            self._console.print("[dim](no text response)[/]")

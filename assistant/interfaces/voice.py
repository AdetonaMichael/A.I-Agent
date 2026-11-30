from __future__ import annotations

import argparse
import asyncio

from rich.console import Console

from ..config import get_settings
from ..voice import VoiceError
from ..voice.session import run_voice_session


def _list_devices() -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise VoiceError(
            "Audio support is missing. Run 'pip install -r requirements-voice.txt'."
        ) from exc

    for index, device in enumerate(sd.query_devices()):
        directions = []
        if device["max_input_channels"]:
            directions.append("input")
        if device["max_output_channels"]:
            directions.append("output")
        print(f"{index}: {device['name']} ({', '.join(directions) or 'no audio channels'})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the optional local voice interface.")
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="list audio device indexes and exit",
    )
    args = parser.parse_args()
    console = Console()

    try:
        if args.list_devices:
            _list_devices()
            return

        settings = get_settings()
        if not settings.voice_enabled:
            raise VoiceError(
                "Voice is disabled. Set VOICE_ENABLED=true in .env to enable it."
            )
        asyncio.run(run_voice_session(settings))
    except KeyboardInterrupt:
        console.print("\n[dim]Voice session ended.[/]")
    except VoiceError as exc:
        console.print(f"[red]Voice setup error:[/] {exc}")
        raise SystemExit(1) from exc
    except Exception as exc:
        console.print(f"[red]Voice interface error:[/] {type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()

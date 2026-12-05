from __future__ import annotations

import asyncio
import logging
import threading
from contextlib import suppress

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from rich.console import Console

from ..config import Settings
from ..conversation import ConversationManager
from ..db import get_db, init_db
from ..graph import build_graph
from ..mcp import load_mcp_tools_safe
from ..rendering import TerminalRenderer
from ..tools.browser import close_browser_sessions
from .audio import AudioIO
from .output import StreamingSpeechRenderer
from .stt import WhisperRecognizer
from .tts import PiperSynthesizer
from .vad import SpeechSegmenter

logger = logging.getLogger(__name__)


class PushToTalk:
    def __init__(self, key_name: str) -> None:
        try:
            from pynput import keyboard
        except ImportError as exc:
            from . import VoiceDependencyError

            raise VoiceDependencyError(
                "Push-to-talk keyboard support is missing. Run "
                "'pip install -r requirements-voice.txt', or use "
                "VOICE_INPUT_MODE=continuous."
            ) from exc

        self._pressed = threading.Event()
        self._key_name = key_name.casefold()

        def matches(key) -> bool:  # noqa: ANN001
            if self._key_name == "space":
                return key == keyboard.Key.space
            char = getattr(key, "char", None)
            if char is not None:
                return char.casefold() == self._key_name
            return str(key).removeprefix("Key.").casefold() == self._key_name

        def on_press(key) -> None:  # noqa: ANN001
            if matches(key):
                self._pressed.set()

        def on_release(key) -> None:  # noqa: ANN001
            if matches(key):
                self._pressed.clear()

        self._listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        self._listener.start()

    @property
    def is_pressed(self) -> bool:
        return self._pressed.is_set()

    def close(self) -> None:
        self._listener.stop()


async def _capture_loop(
    *,
    settings: Settings,
    audio: AudioIO,
    segmenter: SpeechSegmenter,
    utterances: asyncio.Queue[bytes],
    speaking: asyncio.Event,
    interrupted: asyncio.Event,
    ptt: PushToTalk | None,
) -> None:
    recording: list[bytes] = []
    recording_ptt = False
    wait_for_ptt_release = False
    max_frames = settings.voice_max_utterance_seconds * 1000 // 20

    def enqueue_utterance(pcm: bytes) -> None:
        if not pcm:
            return
        try:
            utterances.put_nowait(pcm)
        except asyncio.QueueFull:
            logger.warning("Voice input queue is full; discarding an utterance")

    while True:
        frame = await audio.read_frame()
        if settings.voice_input_mode == "continuous":
            result = segmenter.process(frame)
            if result.started and speaking.is_set() and settings.voice_interruptible:
                interrupted.set()
            if result.utterance is not None:
                enqueue_utterance(result.utterance)
            continue

        is_pressed = ptt is not None and ptt.is_pressed
        if wait_for_ptt_release:
            if not is_pressed:
                wait_for_ptt_release = False
            continue
        if is_pressed and not recording_ptt:
            recording_ptt = True
            recording = []
            if speaking.is_set() and settings.voice_interruptible:
                interrupted.set()
        if recording_ptt and is_pressed:
            recording.append(frame)
            if len(recording) >= max_frames:
                enqueue_utterance(b"".join(recording))
                recording = []
                recording_ptt = False
                wait_for_ptt_release = True
        elif recording_ptt:
            enqueue_utterance(b"".join(recording))
            recording = []
            recording_ptt = False


async def _speak_response(
    *,
    agent,
    user_text: str,
    thread_id: str,
    audio: AudioIO,
    synthesizer: PiperSynthesizer,
    console: Console,
    interrupted: asyncio.Event,
) -> None:
    terminal = TerminalRenderer(console)
    terminal.start()

    async def play(payload) -> None:  # noqa: ANN001
        await asyncio.to_thread(
            audio.play,
            payload.pcm,
            payload.sample_rate,
            payload.channels,
        )

    speech = StreamingSpeechRenderer(synthesizer, play)
    speech.start()

    async def stop_speech_on_interrupt() -> None:
        await interrupted.wait()
        audio.stop_playback()
        speech.interrupt()

    interrupt_task = asyncio.create_task(stop_speech_on_interrupt())
    try:
        manager = ConversationManager(agent, thread_id=thread_id, chat_id="cli")
        async for original_chunk in manager.astream(user_text):
            terminal.feed(original_chunk)
            speech.feed(original_chunk)
    except Exception as exc:
        console.print(f"\n[red]Voice response error:[/] {type(exc).__name__}: {exc}")
    finally:
        interrupt_task.cancel()
        with suppress(asyncio.CancelledError):
            await interrupt_task
        terminal.finish()
        await speech.finish()
        if speech.error is not None:
            console.print(
                f"[yellow]Speech output unavailable:[/] "
                f"{type(speech.error).__name__}: {speech.error}"
            )


async def run_voice_session(settings: Settings) -> None:
    settings.ensure_dirs()
    init_db(settings.memory_db)
    console = Console()
    console.print(
        f"[bold cyan]{settings.app_name} voice[/] "
        f"[dim]({settings.describe_model()})[/]"
    )
    console.print(
        f"Input: {settings.voice_input_mode}; hold "
        f"{settings.voice_ptt_key!r} to speak"
        if settings.voice_input_mode == "push_to_talk"
        else "Input: continuous listening"
    )

    async with AsyncSqliteSaver.from_conn_string(str(settings.checkpoint_db)) as saver:
        mcp_tools, _mcp_error = await load_mcp_tools_safe(settings)
        agent = build_graph(
            settings=settings,
            checkpointer=saver,
            extra_tools=mcp_tools,
        )
        recognizer = WhisperRecognizer(settings)
        synthesizer = PiperSynthesizer(settings)
        segmenter = SpeechSegmenter(settings)
        utterances: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
        speaking = asyncio.Event()
        interrupted = asyncio.Event()
        capture_task: asyncio.Task | None = None
        ptt: PushToTalk | None = None
        audio: AudioIO | None = None

        try:
            ptt = (
                PushToTalk(settings.voice_ptt_key)
                if settings.voice_input_mode == "push_to_talk"
                else None
            )
            audio = AudioIO(settings)
            audio.start()
            capture_task = asyncio.create_task(
                _capture_loop(
                    settings=settings,
                    audio=audio,
                    segmenter=segmenter,
                    utterances=utterances,
                    speaking=speaking,
                    interrupted=interrupted,
                    ptt=ptt,
                )
            )
            console.print("[dim]Voice ready. Press Ctrl+C to exit.[/]")
            while True:
                next_utterance = asyncio.create_task(utterances.get())
                done, _ = await asyncio.wait(
                    {next_utterance, capture_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if capture_task in done:
                    next_utterance.cancel()
                    with suppress(asyncio.CancelledError):
                        await next_utterance
                    failed_capture = capture_task
                    capture_task = None
                    await failed_capture
                pcm = next_utterance.result()
                console.print("[bold cyan]you >[/] ", end="")
                text = await recognizer.transcribe(pcm)
                console.print(text or "[dim](no speech recognized)[/]")
                if not text:
                    continue

                interrupted.clear()
                speaking.set()
                response_task = asyncio.create_task(
                    _speak_response(
                        agent=agent,
                        user_text=text,
                        thread_id=get_db().get_conversation_thread("local-cli"),
                        audio=audio,
                        synthesizer=synthesizer,
                        console=console,
                        interrupted=interrupted,
                    )
                )
                interrupt_task = asyncio.create_task(interrupted.wait())
                done, _ = await asyncio.wait(
                    {response_task, interrupt_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if interrupt_task in done and interrupted.is_set():
                    audio.stop_playback()
                    await response_task
                    console.print("[dim]Interrupted; listening for your next turn.[/]")
                else:
                    await response_task
                interrupt_task.cancel()
                with suppress(asyncio.CancelledError):
                    await interrupt_task
                speaking.clear()
                interrupted.clear()
        finally:
            speaking.clear()
            if capture_task is not None:
                capture_task.cancel()
                with suppress(asyncio.CancelledError):
                    await capture_task
            if ptt is not None:
                ptt.close()
            if audio is not None:
                audio.close()
            await asyncio.to_thread(close_browser_sessions)

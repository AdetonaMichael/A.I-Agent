from __future__ import annotations

import asyncio
import io
from collections.abc import Awaitable, Callable

from .normalizer import SpeechTextNormalizer
from .tts import AudioPayload, PiperSynthesizer


class StreamingSpeechRenderer:
    """Prepare complete phrases from original chunks and synthesize independently."""

    def __init__(
        self,
        synthesizer: PiperSynthesizer,
        play: Callable[[AudioPayload], Awaitable[None]],
        *,
        synthesis_lock: asyncio.Lock | None = None,
    ) -> None:
        self._synthesizer = synthesizer
        self._play = play
        self._synthesis_lock = synthesis_lock
        self._normalizer = SpeechTextNormalizer()
        self._phrases: asyncio.Queue[str | None] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._interrupted = False
        self.error: Exception | None = None

    def start(self) -> None:
        if self._task is not None:
            raise RuntimeError("speech renderer has already started")
        self._task = asyncio.create_task(self._run())

    def feed(self, original_chunk: str) -> None:
        for phrase in self._normalizer.feed(original_chunk):
            self._phrases.put_nowait(phrase)

    def interrupt(self) -> None:
        self._interrupted = True

    async def finish(self) -> None:
        if self._task is None:
            return
        for phrase in self._normalizer.finish():
            self._phrases.put_nowait(phrase)
        self._phrases.put_nowait(None)
        await self._task

    async def _run(self) -> None:
        while (phrase := await self._phrases.get()) is not None:
            if self.error is not None or self._interrupted:
                continue
            try:
                if self._synthesis_lock is None:
                    payload = await self._synthesizer.synthesize(phrase)
                else:
                    async with self._synthesis_lock:
                        payload = await self._synthesizer.synthesize(phrase)
                if payload is not None and not self._interrupted:
                    await self._play(payload)
            except Exception as exc:
                self.error = exc


def combine_audio_payloads(payloads: list[AudioPayload]) -> AudioPayload | None:
    if not payloads:
        return None
    first = payloads[0]
    if any(
        payload.sample_rate != first.sample_rate or payload.channels != first.channels
        for payload in payloads[1:]
    ):
        raise ValueError("TTS returned audio chunks with inconsistent formats.")
    return AudioPayload(
        pcm=b"".join(payload.pcm for payload in payloads),
        sample_rate=first.sample_rate,
        channels=first.channels,
    )


def encode_ogg_opus(payload: AudioPayload) -> bytes:
    """Encode synthesized PCM as an OGG/Opus stream suitable for Telegram voice notes."""
    try:
        import av
        import numpy as np
    except ImportError as exc:
        from . import VoiceDependencyError

        raise VoiceDependencyError(
            "OGG/Opus support is missing. Run 'pip install -r requirements-voice.txt'."
        ) from exc

    if payload.channels not in {1, 2}:
        raise ValueError("Voice-note audio must have one or two channels.")
    if not payload.pcm:
        raise ValueError("Cannot encode empty audio.")

    input_layout = "mono" if payload.channels == 1 else "stereo"
    audio = np.frombuffer(payload.pcm, dtype=np.int16)
    if audio.size % payload.channels:
        raise ValueError("TTS returned incomplete PCM audio frames.")
    audio = audio.reshape((payload.channels, -1))

    buffer = io.BytesIO()
    container = av.open(buffer, mode="w", format="ogg")
    try:
        stream = container.add_stream("libopus", rate=48_000)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(audio, format="s16", layout=input_layout)
        frame.sample_rate = payload.sample_rate
        resampler = av.AudioResampler(format="s16", layout="mono", rate=48_000)
        for resampled in resampler.resample(frame):
            for packet in stream.encode(resampled):
                container.mux(packet)
        for resampled in resampler.resample(None):
            for packet in stream.encode(resampled):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    except Exception as exc:
        raise ValueError(f"Could not encode Telegram voice-note audio: {exc}") from exc
    finally:
        container.close()
    return buffer.getvalue()

from __future__ import annotations

import asyncio
import logging
import threading

from ..config import Settings
from . import VoiceDependencyError, VoiceDeviceError

logger = logging.getLogger(__name__)


class AudioIO:
    def __init__(self, settings: Settings) -> None:
        try:
            import sounddevice
        except ImportError as exc:
            raise VoiceDependencyError(
                "Voice audio support is missing. Install it with "
                "'pip install -r requirements-voice.txt'."
            ) from exc

        self._sounddevice = sounddevice
        self._settings = settings
        self._loop = asyncio.get_running_loop()
        self._frames: asyncio.Queue[bytes] = asyncio.Queue(maxsize=150)
        self._closing = threading.Event()
        self._dropped_frames = 0
        self._frame_samples = settings.voice_sample_rate // 50
        try:
            self._stream = sounddevice.RawInputStream(
                samplerate=settings.voice_sample_rate,
                blocksize=self._frame_samples,
                channels=1,
                dtype="int16",
                device=settings.voice_device_index,
                callback=self._on_audio,
            )
        except sounddevice.PortAudioError as exc:
            raise VoiceDeviceError(
                "Could not configure the microphone. Check the selected device and "
                "VOICE_SAMPLE_RATE, or run the voice command with --list-devices."
            ) from exc

    def _on_audio(self, data, frames, time_info, status) -> None:  # noqa: ANN001
        if status:
            logger.warning("Audio input status: %s", status)
        if not self._closing.is_set():
            try:
                self._loop.call_soon_threadsafe(self._enqueue_frame, bytes(data))
            except RuntimeError:
                if not self._closing.is_set():
                    logger.exception("Could not deliver a microphone frame to the event loop")

    def _enqueue_frame(self, frame: bytes) -> None:
        if self._frames.full():
            self._frames.get_nowait()
            self._dropped_frames += 1
            if self._dropped_frames == 1 or self._dropped_frames % 100 == 0:
                logger.warning("Dropped %s delayed microphone frames", self._dropped_frames)
        self._frames.put_nowait(frame)

    async def read_frame(self) -> bytes:
        return await self._frames.get()

    def start(self) -> None:
        try:
            self._stream.start()
        except self._sounddevice.PortAudioError as exc:
            raise VoiceDeviceError(
                "Could not open the microphone. Check microphone permissions and "
                "VOICE_DEVICE_INDEX, or run the voice command with --list-devices."
            ) from exc

    def play(self, pcm: bytes, sample_rate: int, channels: int) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise VoiceDependencyError(
                "NumPy is required for voice playback. Reinstall "
                "'requirements-voice.txt'."
            ) from exc

        audio = np.frombuffer(pcm, dtype=np.int16)
        if channels > 1:
            audio = audio.reshape((-1, channels))
        try:
            self._sounddevice.play(
                audio,
                samplerate=sample_rate,
                device=self._settings.voice_output_device_index,
                blocking=True,
            )
        except self._sounddevice.PortAudioError as exc:
            raise VoiceDeviceError(
                "Could not play audio. Check speaker permissions and "
                "VOICE_OUTPUT_DEVICE_INDEX, or run the voice command with --list-devices."
            ) from exc

    def stop_playback(self) -> None:
        self._sounddevice.stop()

    def close(self) -> None:
        self._closing.set()
        self.stop_playback()
        if self._stream.active:
            self._stream.stop()
        self._stream.close()

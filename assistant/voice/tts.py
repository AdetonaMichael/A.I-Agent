from __future__ import annotations

import asyncio
import subprocess
import sys
from dataclasses import dataclass

from ..config import Settings
from . import VoiceDependencyError, VoiceModelError


@dataclass(frozen=True)
class AudioPayload:
    pcm: bytes
    sample_rate: int
    channels: int


class PiperSynthesizer:
    def __init__(self, settings: Settings) -> None:
        if settings.voice_tts_engine != "piper":
            raise ValueError(
                f"Unsupported VOICE_TTS_ENGINE {settings.voice_tts_engine!r}; "
                "the available engine is 'piper'."
            )
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise VoiceDependencyError(
                "Piper is not installed. Run 'pip install -r requirements-voice.txt'."
            ) from exc

        self._voice_name = settings.voice_tts_voice
        self._model_dir = settings.voice_models_dir / "piper"
        self._model_dir.mkdir(parents=True, exist_ok=True)
        model_path = self._model_dir / f"{self._voice_name}.onnx"
        if not model_path.is_file():
            self._download_voice()
        if not model_path.is_file():
            raise VoiceModelError(
                f"Piper voice {self._voice_name!r} was not found after download. "
                "Check the voice ID and model directory."
            )

        try:
            self._voice = PiperVoice.load(str(model_path))
        except Exception as exc:
            raise VoiceModelError(
                f"Could not load Piper voice {self._voice_name!r}: {exc}"
            ) from exc

    def _download_voice(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "piper.download_voices",
                self._voice_name,
                "--data-dir",
                str(self._model_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            details = result.stderr.strip() or result.stdout.strip()
            raise VoiceModelError(
                f"Could not download Piper voice {self._voice_name!r}. "
                f"Check the voice ID and your network connection. {details}"
            )

    async def synthesize(self, text: str) -> AudioPayload | None:
        return await asyncio.to_thread(self._synthesize, text)

    def _synthesize(self, text: str) -> AudioPayload | None:
        chunks = list(self._voice.synthesize(text))
        if not chunks:
            return None
        first = chunks[0]
        return AudioPayload(
            pcm=b"".join(chunk.audio_int16_bytes for chunk in chunks),
            sample_rate=first.sample_rate,
            channels=first.sample_channels,
        )

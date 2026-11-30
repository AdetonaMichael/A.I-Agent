from __future__ import annotations

import asyncio
import io

from ..config import Settings
from . import VoiceDependencyError, VoiceModelError


class WhisperRecognizer:
    def __init__(self, settings: Settings) -> None:
        if settings.voice_stt_engine != "faster-whisper":
            raise ValueError(
                f"Unsupported VOICE_STT_ENGINE {settings.voice_stt_engine!r}; "
                "the available engine is 'faster-whisper'."
            )
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceDependencyError(
                "faster-whisper is not installed. Run "
                "'pip install -r requirements-voice.txt'."
            ) from exc

        try:
            self._model = WhisperModel(
                settings.voice_stt_model,
                device="cpu",
                compute_type="int8",
                download_root=str(settings.voice_models_dir / "whisper"),
            )
        except Exception as exc:
            raise VoiceModelError(
                f"Could not load Whisper model {settings.voice_stt_model!r}: {exc}"
            ) from exc
        self._language = None if settings.voice_language == "auto" else settings.voice_language
        self._sample_rate = settings.voice_sample_rate

    async def transcribe(self, pcm: bytes) -> str:
        return await asyncio.to_thread(self._transcribe, pcm)

    async def transcribe_encoded_audio(self, encoded_audio: bytes) -> str:
        return await asyncio.to_thread(self._transcribe_encoded_audio, encoded_audio)

    def _transcribe(self, pcm: bytes) -> str:
        try:
            import numpy as np
        except ImportError as exc:
            raise VoiceDependencyError(
                "NumPy is required for voice transcription. Reinstall "
                "'requirements-voice.txt'."
            ) from exc

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if self._sample_rate != 16_000:
            target_length = round(len(audio) * 16_000 / self._sample_rate)
            source_positions = np.arange(len(audio), dtype=np.float32)
            target_positions = np.arange(target_length, dtype=np.float32) * (
                self._sample_rate / 16_000
            )
            audio = np.interp(target_positions, source_positions, audio).astype(np.float32)
        return self._transcribe_audio(audio)

    def _transcribe_encoded_audio(self, encoded_audio: bytes) -> str:
        if not encoded_audio:
            raise ValueError("The uploaded audio is empty.")
        try:
            import av
            import numpy as np
        except ImportError as exc:
            raise VoiceDependencyError(
                "PyAV and NumPy are required to process Telegram voice notes. "
                "Run 'pip install -r requirements-voice.txt'."
            ) from exc

        try:
            samples = []
            with av.open(io.BytesIO(encoded_audio)) as container:
                audio_stream = next(
                    (stream for stream in container.streams if stream.type == "audio"),
                    None,
                )
                if audio_stream is None:
                    raise ValueError("The uploaded file contains no audio stream.")
                resampler = av.AudioResampler(
                    format="s16",
                    layout="mono",
                    rate=16_000,
                )
                for frame in container.decode(audio=audio_stream.index):
                    samples.extend(
                        resampled.to_ndarray().reshape(-1)
                        for resampled in resampler.resample(frame)
                    )
                samples.extend(
                    resampled.to_ndarray().reshape(-1)
                    for resampled in resampler.resample(None)
                )
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("The uploaded file"):
                raise
            raise VoiceModelError(
                f"Could not decode the uploaded audio: {exc}"
            ) from exc

        if not samples:
            raise ValueError("The uploaded audio contains no decodable samples.")
        audio = np.concatenate(samples).astype(np.float32) / 32768.0
        return self._transcribe_audio(audio)

    def _transcribe_audio(self, audio) -> str:  # noqa: ANN001
        segments, _ = self._model.transcribe(
            audio,
            language=self._language,
            beam_size=1,
            vad_filter=False,
        )
        return "".join(segment.text for segment in segments).strip()

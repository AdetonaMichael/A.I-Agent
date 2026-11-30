from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from ..config import Settings
from . import VoiceDependencyError


@dataclass(frozen=True)
class VADResult:
    started: bool = False
    utterance: bytes | None = None


class SpeechSegmenter:
    def __init__(
        self,
        settings: Settings,
        *,
        detector=None,
        frame_ms: int = 20,
    ) -> None:
        if settings.voice_vad_engine != "webrtcvad":
            raise ValueError(
                f"Unsupported VOICE_VAD_ENGINE {settings.voice_vad_engine!r}; "
                "the available engine is 'webrtcvad'."
            )
        if detector is None:
            try:
                import webrtcvad
            except ImportError as exc:
                raise VoiceDependencyError(
                    "WebRTC VAD is not installed. Run "
                    "'pip install -r requirements-voice.txt'."
                ) from exc
            detector = webrtcvad.Vad(settings.voice_vad_sensitivity)

        self._detector = detector
        self._sample_rate = settings.voice_sample_rate
        self._frame_ms = frame_ms
        self._frame_bytes = self._sample_rate * frame_ms // 1000 * 2
        self._end_silence_ms = settings.voice_end_silence_ms
        self._max_frames = settings.voice_max_utterance_seconds * 1000 // frame_ms
        self._pre_roll: deque[bytes] = deque(maxlen=15)
        self._utterance: list[bytes] = []
        self._speech_frames = 0
        self._silence_ms = 0
        self._active = False

    def process(self, frame: bytes) -> VADResult:
        if len(frame) != self._frame_bytes:
            raise ValueError(
                f"Expected a {self._frame_bytes}-byte audio frame, received {len(frame)}."
            )

        is_speech = self._detector.is_speech(frame, self._sample_rate)
        if not self._active:
            self._pre_roll.append(frame)
            self._speech_frames = self._speech_frames + 1 if is_speech else 0
            if self._speech_frames < 3:
                return VADResult()
            self._active = True
            self._utterance = list(self._pre_roll)
            self._silence_ms = 0
            return VADResult(started=True)

        self._utterance.append(frame)
        if is_speech:
            self._silence_ms = 0
        else:
            self._silence_ms += self._frame_ms

        if (
            self._silence_ms >= self._end_silence_ms
            or len(self._utterance) >= self._max_frames
        ):
            utterance = b"".join(self._utterance)
            self._reset()
            return VADResult(utterance=utterance)
        return VADResult()

    def _reset(self) -> None:
        self._pre_roll.clear()
        self._utterance = []
        self._speech_frames = 0
        self._silence_ms = 0
        self._active = False

from __future__ import annotations

import builtins
import asyncio
import importlib

import pytest

from assistant.config import Settings
from assistant.voice.normalizer import SpeechTextNormalizer, normalize_speech_text
from assistant.voice.output import StreamingSpeechRenderer
from assistant.voice.tts import AudioPayload
from assistant.voice.vad import SpeechSegmenter


class FakeVAD:
    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        return frame[0] == 1


def test_voice_is_disabled_and_model_dir_tracks_data_dir(tmp_path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path)

    assert settings.voice_enabled is False
    assert settings.voice_language == "en"
    assert settings.telegram_voice_replies_enabled is True
    assert settings.voice_models_dir == tmp_path / "voice" / "models"


@pytest.mark.parametrize("sample_rate", [0, 44100])
def test_voice_rejects_unsupported_sample_rates(sample_rate: int) -> None:
    with pytest.raises(ValueError, match="voice_sample_rate"):
        Settings(_env_file=None, voice_sample_rate=sample_rate)


def test_speech_segmenter_starts_and_ends_on_silence(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path,
        voice_end_silence_ms=40,
        voice_max_utterance_seconds=1,
    )
    segmenter = SpeechSegmenter(settings, detector=FakeVAD())
    voiced = b"\x01" * 640
    silence = b"\x00" * 640

    assert not segmenter.process(voiced).started
    assert not segmenter.process(voiced).started
    assert segmenter.process(voiced).started
    assert segmenter.process(silence).utterance is None
    utterance = segmenter.process(silence).utterance

    assert utterance == voiced * 3 + silence * 2


def test_speech_normalizer_emits_complete_sentences_and_keeps_code_intact() -> None:
    normalizer = SpeechTextNormalizer()

    assert normalizer.feed("The **API** is ready. Use `thing.value` next") == [
        "The A P I is ready."
    ]
    assert normalizer.feed(".") == []
    assert normalizer.finish() == ["Use thing.value next."]


def test_speech_normalizer_spells_out_markdown_links_and_code() -> None:
    spoken = normalize_speech_text(
        "Read [the guide](https://example.com/guide). "
        "```python\nprint('hi')\n```"
    )

    assert "the guide, link example dot com slash guide" in spoken
    assert "python code" in spoken
    assert "print open parenthesis" in spoken


def test_speech_normalizer_drops_an_unfinished_code_block() -> None:
    normalizer = SpeechTextNormalizer()

    assert normalizer.feed("The answer is ready. ```python\nprint(") == [
        "The answer is ready."
    ]
    assert normalizer.finish() == []


def test_streaming_speech_renderer_uses_normalized_phrases() -> None:
    class FakeSynthesizer:
        def __init__(self) -> None:
            self.spoken: list[str] = []

        async def synthesize(self, text: str) -> AudioPayload:
            self.spoken.append(text)
            return AudioPayload(b"\0\0", 16_000, 1)

    async def exercise() -> tuple[list[str], list[AudioPayload], str]:
        synthesizer = FakeSynthesizer()
        played: list[AudioPayload] = []

        async def play(payload: AudioPayload) -> None:
            played.append(payload)

        original = "The **API** is ready. `Use this` next."
        renderer = StreamingSpeechRenderer(synthesizer, play)
        renderer.start()
        renderer.feed(original[:20])
        renderer.feed(original[20:])
        await renderer.finish()
        return synthesizer.spoken, played, original

    spoken, played, original = asyncio.run(exercise())

    assert spoken == ["The A P I is ready.", "Use this next."]
    assert len(played) == 2
    assert original == "The **API** is ready. `Use this` next."


def test_barge_in_discards_pending_speech_without_cancelling_the_stream() -> None:
    async def exercise() -> tuple[list[str], list[AudioPayload]]:
        synthesis_started = asyncio.Event()
        release_synthesis = asyncio.Event()
        spoken: list[str] = []
        played: list[AudioPayload] = []

        class DelayedSynthesizer:
            async def synthesize(self, text: str) -> AudioPayload:
                spoken.append(text)
                synthesis_started.set()
                await release_synthesis.wait()
                return AudioPayload(b"\0\0", 16_000, 1)

        async def play(payload: AudioPayload) -> None:
            played.append(payload)

        renderer = StreamingSpeechRenderer(DelayedSynthesizer(), play)
        renderer.start()
        renderer.feed("First sentence. ")
        await synthesis_started.wait()
        renderer.interrupt()
        renderer.feed("The agent can still finish its response.")
        release_synthesis.set()
        await renderer.finish()
        return spoken, played

    spoken, played = asyncio.run(exercise())

    assert spoken == ["First sentence."]
    assert played == []


def test_speech_synthesis_failure_is_reported_without_raising() -> None:
    class FailedSynthesizer:
        async def synthesize(self, _text: str) -> AudioPayload:
            raise RuntimeError("synthesis failed")

    async def exercise() -> Exception | None:
        renderer = StreamingSpeechRenderer(FailedSynthesizer(), lambda _payload: asyncio.sleep(0))
        renderer.start()
        renderer.feed("The text response remains available. ")
        await renderer.finish()
        return renderer.error

    error = asyncio.run(exercise())

    assert isinstance(error, RuntimeError)
    assert str(error) == "synthesis failed"


def test_voice_entrypoint_import_does_not_require_voice_extras(monkeypatch) -> None:
    original_import = builtins.__import__
    optional_packages = {"faster_whisper", "piper", "webrtcvad", "sounddevice", "pynput"}

    def import_without_voice_extras(name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003
        if name.split(".", 1)[0] in optional_packages:
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_voice_extras)
    module = importlib.import_module("assistant.interfaces.voice")

    assert callable(module.main)

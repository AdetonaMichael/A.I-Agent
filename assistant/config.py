from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration comes from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- identity -----------------------------------------------------------
    app_name: str = "Remonode Assistant"
    timezone: str = "Africa/Lagos"
    data_dir: Path = Path("data")

    # --- model --------------------------------------------------------------
    llm_provider: str = "groq"
    llm_model: str = "openai/gpt-oss-120b"
    llm_fallbacks: str = ""
    temperature: float = 0.3
    max_output_tokens: int = 2048

    # --- provider keys ------------------------------------------------------
    groq_api_key: str | None = None
    google_api_key: str | None = None
    openrouter_api_key: str | None = None
    openai_api_key: str | None = None

    # --- interfaces ---------------------------------------------------------
    api_token: str | None = None
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    telegram_bot_token: str | None = None
    telegram_allowed_user_ids: str = ""
    telegram_voice_replies_enabled: bool = True
    browser_enabled: bool = False
    browser_allowed_domains: str = "localhost,127.0.0.1,::1"

    # --- optional outgoing email -------------------------------------------
    mail_smtp_host: str | None = None
    mail_smtp_port: int = 587
    mail_smtp_username: str | None = None
    mail_smtp_password: SecretStr | None = None
    mail_smtp_use_ssl: bool = False
    mail_from_address: str | None = None
    mail_from_name: str = "Remonode Assistant"

    # --- guardrails ---------------------------------------------------------
    max_model_calls_per_run: int = 12
    max_tool_calls_per_run: int = 10
    http_timeout: float = 30.0
    max_fetch_chars: int = 12_000

    # --- optional local voice interface -----------------------------------
    voice_enabled: bool = False
    voice_stt_engine: str = "faster-whisper"
    voice_stt_model: str = "base"
    voice_tts_engine: str = "piper"
    voice_tts_voice: str = "en_US-hifi_tts_92-medium"
    voice_vad_engine: str = "webrtcvad"
    voice_language: str = "en"
    voice_sample_rate: int = 16_000
    voice_vad_sensitivity: int = 2
    voice_input_mode: Literal["push_to_talk", "continuous"] = "push_to_talk"
    voice_ptt_key: str = "space"
    voice_interruptible: bool = True
    voice_device_index: int | None = None
    voice_output_device_index: int | None = None
    voice_end_silence_ms: int = 700
    voice_max_utterance_seconds: int = 30
    voice_model_dir: Path | None = None

    @field_validator("data_dir", "voice_model_dir", mode="before")
    @classmethod
    def _expand_home(cls, value: object) -> object:
        if isinstance(value, str):
            return Path(value).expanduser()
        return value

    @field_validator("voice_sample_rate")
    @classmethod
    def _validate_voice_sample_rate(cls, value: int) -> int:
        if value not in {8_000, 16_000, 32_000, 48_000}:
            raise ValueError("voice_sample_rate must be 8000, 16000, 32000, or 48000")
        return value

    @field_validator("voice_vad_sensitivity")
    @classmethod
    def _validate_voice_vad_sensitivity(cls, value: int) -> int:
        if value not in range(4):
            raise ValueError("voice_vad_sensitivity must be between 0 and 3")
        return value

    @field_validator("voice_end_silence_ms", "voice_max_utterance_seconds")
    @classmethod
    def _validate_positive_voice_limits(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("voice timing limits must be greater than zero")
        return value

    @field_validator("mail_smtp_port")
    @classmethod
    def _validate_mail_smtp_port(cls, value: int) -> int:
        if not 1 <= value <= 65_535:
            raise ValueError("mail_smtp_port must be between 1 and 65535")
        return value

    # --- derived paths ------------------------------------------------------
    @property
    def memory_db(self) -> Path:
        return self.data_dir / "assistant.db"

    @property
    def checkpoint_db(self) -> Path:
        return self.data_dir / "checkpoints.db"

    @property
    def workspace(self) -> Path:
        return self.data_dir / "workspace"

    @property
    def voice_models_dir(self) -> Path:
        return self.voice_model_dir or self.data_dir / "voice" / "models"

    @property
    def allowed_telegram_ids(self) -> set[int]:
        ids: set[int] = set()
        for raw in self.telegram_allowed_user_ids.split(","):
            raw = raw.strip()
            if raw:
                ids.add(int(raw))
        return ids

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.workspace.mkdir(parents=True, exist_ok=True)

    def describe_model(self) -> str:
        return f"{self.llm_provider}:{self.llm_model}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

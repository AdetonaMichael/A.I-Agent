from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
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

    # --- guardrails ---------------------------------------------------------
    max_model_calls_per_run: int = 12
    max_tool_calls_per_run: int = 10
    http_timeout: float = 30.0
    max_fetch_chars: int = 12_000

    @field_validator("data_dir", mode="before")
    @classmethod
    def _expand_home(cls, value: object) -> object:
        if isinstance(value, str):
            return Path(value).expanduser()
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

"""Model construction with a free-provider fallback chain.

Every provider used here has a free tier:

  groq          -> https://console.groq.com/keys        (fast, 1000 req/day)
  google_genai  -> https://aistudio.google.com/apikey   (large context, free tier)
  openrouter    -> https://openrouter.ai/keys           (":free" models, 50 req/day)
  openai        -> paid only, kept for compatibility
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from .config import Settings

KEY_HELP = {
    "groq": "GROQ_API_KEY  (free: https://console.groq.com/keys)",
    "google_genai": "GOOGLE_API_KEY  (free: https://aistudio.google.com/apikey)",
    "openrouter": "OPENROUTER_API_KEY  (free models: https://openrouter.ai/keys)",
    "openai": "OPENAI_API_KEY",
}


def parse_spec(spec: str) -> tuple[str, str]:
    """'groq:openai/gpt-oss-120b' -> ('groq', 'openai/gpt-oss-120b')."""
    if ":" not in spec:
        raise ValueError(
            f"Invalid model spec {spec!r}. Expected 'provider:model', "
            f"e.g. 'groq:openai/gpt-oss-120b'."
        )
    provider, model = spec.split(":", 1)
    provider, model = provider.strip().lower(), model.strip()
    if not provider or not model:
        raise ValueError(f"Invalid model spec {spec!r}. Both parts are required.")
    return provider, model


def _require_key(value: str | None, provider: str) -> str:
    if not value:
        raise ValueError(
            f"No API key configured for provider '{provider}'. "
            f"Set {KEY_HELP.get(provider, provider.upper() + '_API_KEY')} in .env"
        )
    return value


def build_chat_model(spec: str, settings: Settings) -> BaseChatModel:
    provider, model = parse_spec(spec)
    common = {
        "temperature": settings.temperature,
        "timeout": settings.http_timeout,
        "max_retries": 2,
    }

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=_require_key(settings.groq_api_key, provider),
            max_tokens=settings.max_output_tokens,
            **common,
        )

    if provider in {"google_genai", "google", "gemini"}:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            api_key=_require_key(settings.google_api_key, provider),
            max_output_tokens=settings.max_output_tokens,
            **common,
        )

    if provider == "openrouter":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=_require_key(settings.openrouter_api_key, provider),
            base_url="https://openrouter.ai/api/v1",
            max_tokens=settings.max_output_tokens,
            default_headers={
                "HTTP-Referer": "https://localhost",
                "X-Title": settings.app_name,
            },
            **common,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=_require_key(settings.openai_api_key, provider),
            max_tokens=settings.max_output_tokens,
            **common,
        )

    raise ValueError(
        f"Unsupported provider {provider!r}. "
        f"Use one of: groq, google_genai, openrouter, openai."
    )


def build_model_chain(settings: Settings) -> tuple[BaseChatModel, list[BaseChatModel]]:
    """Return (primary, fallbacks). Fallbacks are built eagerly so that a
    missing key fails loudly at startup instead of at 3am in production."""
    primary = build_chat_model(settings.describe_model(), settings)
    fallbacks: list[BaseChatModel] = []
    for spec in settings.llm_fallbacks.split(","):
        spec = spec.strip()
        if spec:
            fallbacks.append(build_chat_model(spec, settings))
    return primary, fallbacks

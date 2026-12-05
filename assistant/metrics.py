"""Per-turn telemetry: tokens, latency, tools and fallback usage.

Metrics are best-effort. A failure to record must never break a conversation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from .db import get_db

logger = logging.getLogger(__name__)


def _model_name(value: str | None) -> str:
    """Reduce provider-prefixed names so fallback detection is reliable."""
    if not value:
        return ""
    name = value.strip()
    if ":" in name:
        name = name.split(":", 1)[1]
    if name.startswith("models/"):
        name = name[len("models/") :]
    return name


@dataclass
class TurnMetrics(BaseCallbackHandler):
    """Collect one turn's cost and outcome, then persist a single row."""

    interface: str
    chat_id: str
    primary_model: str | None = None
    started: float = field(default_factory=time.monotonic)
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    _finished: bool = False

    # --- LangChain callback hooks -----------------------------------------
    def on_tool_start(self, serialized: dict[str, Any], input_str: str, **kwargs: Any) -> None:
        self.tool_calls += 1

    def on_chat_model_end(self, response: Any, **kwargs: Any) -> None:
        try:
            self._consume_response(response)
        except Exception:  # pragma: no cover - telemetry must stay non-fatal
            logger.debug("Could not read chat-model usage", exc_info=True)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        try:
            self._consume_response(response)
        except Exception:  # pragma: no cover
            logger.debug("Could not read LLM usage", exc_info=True)

    def _consume_response(self, response: Any) -> None:
        llm_output = getattr(response, "llm_output", None) or {}
        if isinstance(llm_output, dict):
            usage = llm_output.get("token_usage") or llm_output.get("usage") or {}
            if isinstance(usage, dict):
                self._merge_usage(
                    usage.get("prompt_tokens", usage.get("input_tokens")),
                    usage.get("completion_tokens", usage.get("output_tokens")),
                )
            reported = llm_output.get("model_name") or llm_output.get("model")
            if reported:
                self.model = str(reported)

        for generation_list in getattr(response, "generations", None) or []:
            for generation in generation_list:
                message = getattr(generation, "message", None)
                if message is not None:
                    self.observe_message(message)

    # --- streaming / direct message hooks ---------------------------------
    def observe_message(self, message: Any) -> None:
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict):
            self._merge_usage(
                usage.get("input_tokens"),
                usage.get("output_tokens"),
            )

        metadata = getattr(message, "response_metadata", None) or {}
        if isinstance(metadata, dict):
            reported = (
                metadata.get("model_name")
                or metadata.get("model")
                or (metadata.get("token_usage") or {}).get("model_name")
            )
            if reported:
                self.model = str(reported)

    def observe_chunk(self, chunk: Any) -> None:
        self.observe_message(chunk)

    def _merge_usage(self, input_tokens: Any, output_tokens: Any) -> None:
        try:
            if input_tokens is not None:
                self.input_tokens = max(self.input_tokens, int(input_tokens))
            if output_tokens is not None:
                self.output_tokens = max(self.output_tokens, int(output_tokens))
        except (TypeError, ValueError):
            return

    # --- completion --------------------------------------------------------
    def finish(self, *, success: bool, error: BaseException | None = None) -> None:
        if self._finished:
            return
        self._finished = True

        latency_ms = max(0, int((time.monotonic() - self.started) * 1000))
        actual_model = self.model or self.primary_model
        fallback_used = bool(
            self.primary_model
            and actual_model
            and _model_name(actual_model) != _model_name(self.primary_model)
        )
        error_type = type(error).__name__ if error is not None else None

        logger.info(
            "turn interface=%s chat=%s model=%s input_tokens=%d output_tokens=%d "
            "latency_ms=%d tools=%d fallback=%s success=%s%s",
            self.interface,
            self.chat_id,
            actual_model or "unknown",
            self.input_tokens,
            self.output_tokens,
            latency_ms,
            self.tool_calls,
            fallback_used,
            success,
            f" error={error_type}" if error_type else "",
        )

        try:
            get_db().record_turn(
                interface=self.interface,
                chat_id=self.chat_id,
                model=actual_model,
                input_tokens=self.input_tokens,
                output_tokens=self.output_tokens,
                latency_ms=latency_ms,
                tool_calls=self.tool_calls,
                fallback_used=fallback_used,
                success=success,
                error_type=error_type,
            )
        except Exception:
            # No database (e.g. a unit test) or a locked file: never fatal.
            logger.debug("Could not persist turn metrics", exc_info=True)

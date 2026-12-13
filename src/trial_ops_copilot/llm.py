"""Chat model factory. Claude by default (LLM_PROVIDER / LLM_MODEL in .env)."""

from __future__ import annotations

from typing import Any

from trial_ops_copilot.config import Settings, get_settings


def get_chat_model(settings: Settings | None = None, **kwargs: Any):
    s = settings or get_settings()
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        if s.anthropic_api_key is None:
            raise RuntimeError("ANTHROPIC_API_KEY is not set: add it to .env")
        # No temperature: recent Claude models (e.g. Sonnet 5.5) only accept the default.
        return ChatAnthropic(
            model=s.llm_model,
            api_key=s.anthropic_api_key,
            max_tokens=kwargs.pop("max_tokens", 2048),
            **kwargs,
        )
    raise RuntimeError(
        f"LLM_PROVIDER={s.llm_provider!r} is not wired yet: install langchain-openai and add it"
    )

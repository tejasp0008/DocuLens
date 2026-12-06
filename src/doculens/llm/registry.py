"""Building the configured client, so no caller names a provider.

The project rule is that every interchangeable component is chosen by config.
This is the one place that maps ``llm.provider`` onto a class, which means a
call site asks for "the client" and gets whatever the YAML says -- mock in
tests and offline runs, Groq or Ollama or Anthropic when a key is present.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from doculens.config import Config, LLMConfig
from doculens.llm.anthropic_client import AnthropicClient
from doculens.llm.base import LLMClient, LLMConfigError
from doculens.llm.cache import ResponseCache
from doculens.llm.client import RetryPolicy
from doculens.llm.limits import DailyBudget, SlidingWindowLimiter
from doculens.llm.mock import MockLLM
from doculens.llm.openai_compatible import OpenAICompatibleClient

logger = logging.getLogger(__name__)

PROVIDERS = ("mock", "openai_compatible", "anthropic")
"""Provider names accepted by ``llm.provider``."""


def _shared(config: Config, llm: LLMConfig) -> dict[str, Any]:
    """Build the machinery every provider is given.

    Args:
        config: Validated configuration, for path resolution.
        llm: The ``llm`` section.

    Returns:
        Keyword arguments for :class:`~doculens.llm.client.BaseLLMClient`.
    """
    cache_dir = config.paths.root / llm.cache_dir
    return {
        "temperature": llm.temperature,
        "max_tokens": llm.max_tokens,
        "cache": ResponseCache(cache_dir, enabled=llm.cache_enabled),
        "limiter": SlidingWindowLimiter(
            requests_per_minute=llm.requests_per_minute,
            tokens_per_minute=llm.tokens_per_minute,
        ),
        "budget": DailyBudget(
            requests_per_day=llm.requests_per_day,
            tokens_per_day=llm.tokens_per_day,
            state_path=config.paths.root / llm.budget_path,
        ),
        "retry": RetryPolicy(
            max_attempts=llm.max_attempts,
            base_delay_s=llm.base_delay_s,
            max_delay_s=llm.max_delay_s,
            jitter=llm.jitter,
        ),
        "seed": config.seed,
    }


def build_client(config: Config, provider: str | None = None, **overrides: Any) -> LLMClient:
    """Build the configured LLM client.

    Args:
        config: Validated configuration.
        provider: Override for ``llm.provider``, used by ``llm-check``.
        **overrides: Passed through to the client, for tests injecting a
            transport or a fixed key.

    Returns:
        The client.

    Raises:
        LLMConfigError: If the provider is unknown, or its required settings
            are missing.
    """
    llm = config.llm
    name = provider or llm.provider
    if name not in PROVIDERS:
        raise LLMConfigError(f"unknown llm.provider {name!r}; available: {list(PROVIDERS)}")

    shared = _shared(config, llm)
    shared.update(overrides)

    if name == "mock":
        return MockLLM(model=llm.model, **shared)

    if name == "openai_compatible":
        if not llm.base_url:
            raise LLMConfigError(
                "llm.base_url is required for provider 'openai_compatible' "
                "(Groq: https://api.groq.com/openai/v1, Ollama: http://localhost:11434/v1)"
            )
        return OpenAICompatibleClient(
            model=llm.model,
            base_url=llm.base_url,
            api_key_env=llm.api_key_env,
            structured_mode=llm.structured_mode,
            reasoning_effort=llm.reasoning_effort,
            timeout_s=llm.timeout_s,
            require_key=llm.require_key,
            **shared,
        )

    return AnthropicClient(
        model=llm.model,
        api_key_env=llm.api_key_env or "ANTHROPIC_API_KEY",
        timeout_s=llm.timeout_s,
        require_key=llm.require_key,
        **shared,
    )


BUILDERS: dict[str, Callable[..., LLMClient]] = {
    "mock": MockLLM,
    "openai_compatible": OpenAICompatibleClient,
    "anthropic": AnthropicClient,
}
"""Provider name to class, for callers that construct one directly."""

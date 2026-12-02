"""A small Anthropic Messages client.

Kept deliberately minimal: the same transport, limits, cache and validation as
every other provider, with only the wire differences handled here. Those are
that the system prompt is a top-level field rather than a message, that content
comes back as a list of blocks, and that usage is reported as
``input_tokens`` / ``output_tokens``.

There is no native JSON-schema mode here, so structured output is
prompt-directed and validated locally, which is what
:class:`~doculens.llm.client.BaseLLMClient` does for every provider anyway.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from doculens.llm.base import (
    LLMConfigError,
    LLMRateLimitError,
    LLMTransportError,
    Message,
)
from doculens.llm.client import BaseLLMClient, RawCompletion
from doculens.llm.transport import RETRYABLE_STATUS, Transport, UrllibTransport

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"
_MESSAGES_PATH = "messages"


class AnthropicClient(BaseLLMClient):
    """Chat completions against the Anthropic Messages API."""

    provider = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key_env: str = "ANTHROPIC_API_KEY",
        api_key: str | None = None,
        timeout_s: float = 60.0,
        transport: Transport | None = None,
        require_key: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialise the client.

        Args:
            model: Model identifier.
            base_url: API root.
            api_key_env: Environment variable holding the key.
            api_key: Key supplied directly, used by tests.
            timeout_s: Per-request timeout.
            transport: HTTP transport; the stdlib one by default.
            require_key: Whether a missing key is an error.
            **kwargs: Passed to :class:`BaseLLMClient`.

        Raises:
            LLMConfigError: If a key is required and absent.
        """
        super().__init__(model, **kwargs)
        self.base_url = base_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._transport = transport or UrllibTransport()
        self._api_key = api_key or os.environ.get(api_key_env, "")
        if require_key and not self._api_key:
            raise LLMConfigError(
                f"no API key found. Set {api_key_env} in your environment or in .env at the "
                f"repository root (see .env.example), then re-run."
            )

    @property
    def url(self) -> str:
        """Return the messages URL."""
        return f"{self.base_url}/{_MESSAGES_PATH}"

    def _request(
        self,
        messages: Sequence[Message],
        options: dict[str, Any],
        schema: type[BaseModel] | None,
    ) -> RawCompletion:
        """Send one Messages request.

        Args:
            messages: The conversation.
            options: Resolved options.
            schema: Requested schema, described in the prompt when given.

        Returns:
            The provider's completion.

        Raises:
            LLMRateLimitError: On a retryable status.
            LLMTransportError: On a non-retryable error or malformed response.
        """
        # Anthropic takes the system prompt out of band.
        system_text = "\n\n".join(m.content for m in messages if m.role == "system")
        turns = [m.model_dump() for m in messages if m.role != "system"]
        if schema is not None:
            turns = [
                *turns,
                {
                    "role": "user",
                    "content": (
                        "Reply with a single JSON object and nothing else. No prose, no code "
                        "fences. It must validate against this JSON Schema:\n"
                        f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
                    ),
                },
            ]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": turns,
            "max_tokens": int(options.get("max_tokens", self.max_tokens)),
            "temperature": float(options.get("temperature", self.temperature)),
        }
        if system_text:
            payload["system"] = system_text

        response = self._transport.post_json(
            self.url,
            payload,
            {"x-api-key": self._api_key, "anthropic-version": API_VERSION},
            self.timeout_s,
        )
        if response.status in RETRYABLE_STATUS:
            error = LLMRateLimitError(f"{self.url} returned {response.status}")
            error.retry_after_s = response.retry_after_s  # type: ignore[attr-defined]
            raise error
        if response.status >= 400:
            raise LLMTransportError(f"{self.url} returned {response.status}: {response.body[:200]}")

        body = response.json()
        blocks = body.get("content") or []
        text = "".join(str(block.get("text", "")) for block in blocks if isinstance(block, dict))
        usage = body.get("usage") or {}
        return RawCompletion(
            text=text,
            prompt_tokens=int(usage.get("input_tokens", 0) or 0),
            completion_tokens=int(usage.get("output_tokens", 0) or 0),
            model=str(body.get("model") or self.model),
            finish_reason=body.get("stop_reason"),
        )

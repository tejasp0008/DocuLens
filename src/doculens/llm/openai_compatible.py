"""A client for any OpenAI-compatible ``/chat/completions`` endpoint.

One implementation covers Groq and a local Ollama, because both speak the same
wire format. Nothing about either is hardcoded: the model, the base URL and the
*name of the environment variable* holding the key all come from config, so
pointing at a third compatible endpoint is a YAML change.

Structured output degrades in three steps, because support varies and a client
that assumes the best one fails on Ollama:

1. ``json_schema`` -- the provider validates against the schema itself.
2. ``json_object`` -- the provider guarantees syntactic JSON, nothing more.
3. ``prompt`` -- the schema is described in the prompt and nothing is
   guaranteed.

Whichever is used, the reply is still validated locally against the Pydantic
model. The provider's mode is an optimisation that reduces retries, never the
thing being trusted.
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
from doculens.llm.schema_tools import strict_schema
from doculens.llm.transport import RETRYABLE_STATUS, Transport, UrllibTransport

logger = logging.getLogger(__name__)

STRUCTURED_MODES = ("json_schema", "json_object", "prompt")
"""Supported structured-output strategies, strongest first."""

_CHAT_PATH = "chat/completions"


class OpenAICompatibleClient(BaseLLMClient):
    """Chat completions against an OpenAI-compatible endpoint."""

    provider = "openai_compatible"

    def __init__(
        self,
        model: str,
        base_url: str,
        *,
        api_key_env: str | None = None,
        api_key: str | None = None,
        structured_mode: str = "json_object",
        reasoning_effort: str | None = None,
        timeout_s: float = 60.0,
        transport: Transport | None = None,
        require_key: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initialise the client.

        Args:
            model: Model identifier, for example ``llama-3.1-8b-instant``.
            base_url: Endpoint root, for example
                ``https://api.groq.com/openai/v1``.
            api_key_env: Environment variable holding the key.
            api_key: Key supplied directly, used by tests. Takes precedence
                over the environment variable.
            structured_mode: One of :data:`STRUCTURED_MODES`.
            reasoning_effort: Provider-side reasoning budget, sent only when
                set. The ``gpt-oss`` family spends completion tokens reasoning
                before emitting content, and the per-minute token ceiling is
                the binding constraint on an evaluation, so this is plumbed
                through rather than left at the provider default.
            timeout_s: Per-request timeout.
            transport: HTTP transport; the stdlib one by default.
            require_key: Whether a missing key is an error. A local Ollama
                needs no real key, so its config sets this false.
            **kwargs: Passed to :class:`BaseLLMClient`.

        Raises:
            LLMConfigError: If the structured mode is unknown, or a key is
                required and absent.
        """
        super().__init__(model, **kwargs)
        if structured_mode not in STRUCTURED_MODES:
            raise LLMConfigError(
                f"llm.structured_mode must be one of {list(STRUCTURED_MODES)}, "
                f"got {structured_mode!r}"
            )
        self.base_url = base_url.rstrip("/")
        self.structured_mode = structured_mode
        self.reasoning_effort = reasoning_effort
        self.timeout_s = float(timeout_s)
        self._transport = transport or UrllibTransport()
        self._api_key_env = api_key_env
        self._api_key = api_key or (os.environ.get(api_key_env, "") if api_key_env else "")
        if require_key and not self._api_key:
            raise LLMConfigError(
                f"no API key found. Set {api_key_env or 'the configured variable'} in your "
                f"environment or in .env at the repository root (see .env.example), then "
                f"re-run. For a local Ollama, set llm.require_key: false instead."
            )

    @property
    def url(self) -> str:
        """Return the chat-completions URL."""
        return f"{self.base_url}/{_CHAT_PATH}"

    def _headers(self) -> dict[str, str]:
        """Return request headers, including authorisation.

        Returns:
            The headers. Never logged unmasked; see
            :func:`doculens.privacy.mask_mapping`.
        """
        # Ollama ignores the header but rejects a malformed one, so a
        # placeholder is sent when no real key is configured.
        return {"authorization": f"Bearer {self._api_key or 'no-key-required'}"}

    def _payload(
        self,
        messages: Sequence[Message],
        options: dict[str, Any],
        schema: type[BaseModel] | None,
    ) -> dict[str, Any]:
        """Build the request body.

        Args:
            messages: The conversation.
            options: Resolved options.
            schema: Requested schema.

        Returns:
            The JSON body.
        """
        wire = [m.model_dump() for m in messages]
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire,
            "temperature": float(options.get("temperature", self.temperature)),
            "max_tokens": int(options.get("max_tokens", self.max_tokens)),
        }
        effort = options.get("reasoning_effort", self.reasoning_effort)
        if effort:
            payload["reasoning_effort"] = str(effort)
        if schema is None:
            return payload

        mode = str(options.get("structured_mode", self.structured_mode))
        if mode == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "schema": strict_schema(schema.model_json_schema()),
                    "strict": True,
                },
            }
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
            payload["messages"] = [*wire, _schema_hint(schema)]
        else:
            payload["messages"] = [*wire, _schema_hint(schema)]
        return payload

    def _request(
        self,
        messages: Sequence[Message],
        options: dict[str, Any],
        schema: type[BaseModel] | None,
    ) -> RawCompletion:
        """Send one chat-completions request.

        Args:
            messages: The conversation.
            options: Resolved options.
            schema: Requested schema.

        Returns:
            The provider's completion.

        Raises:
            LLMRateLimitError: On a retryable status, carrying the server's
                ``Retry-After`` when it sent one.
            LLMTransportError: On a non-retryable error status or a malformed
                response.
        """
        response = self._transport.post_json(
            self.url, self._payload(messages, options, schema), self._headers(), self.timeout_s
        )
        if response.status in RETRYABLE_STATUS:
            error = LLMRateLimitError(
                f"{self.url} returned {response.status}: {_error_message(response.body)}"
            )
            error.retry_after_s = response.retry_after_s  # type: ignore[attr-defined]
            raise error
        if response.status >= 400:
            raise LLMTransportError(
                f"{self.url} returned {response.status}: {_error_message(response.body)}"
            )

        body = response.json()
        choices = body.get("choices") or []
        if not choices:
            raise LLMTransportError(
                f"provider returned no choices: {_error_message(response.body)}"
            )
        first = choices[0] or {}
        text = str((first.get("message") or {}).get("content") or "")
        usage = body.get("usage") or {}
        return RawCompletion(
            text=text,
            prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage.get("completion_tokens", 0) or 0),
            model=str(body.get("model") or self.model),
            finish_reason=first.get("finish_reason"),
        )


def _schema_hint(schema: type[BaseModel]) -> dict[str, str]:
    """Return a message describing the schema for prompt-based JSON.

    Args:
        schema: The expected model.

    Returns:
        A user message carrying the JSON schema.
    """
    return {
        "role": "user",
        "content": (
            "Reply with a single JSON object and nothing else. No prose, no code fences. "
            f"It must validate against this JSON Schema:\n"
            f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
        ),
    }


def _error_message(body: str) -> str:
    """Extract a provider error message from a response body.

    Args:
        body: The raw body.

    Returns:
        The message if one can be found, else a truncated body.
    """
    try:
        parsed = json.loads(body or "{}")
    except json.JSONDecodeError:
        return body[:200]
    if isinstance(parsed, dict):
        error = parsed.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str):
            return error
    return body[:200]

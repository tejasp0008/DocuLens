"""The LLM abstraction: messages in, a typed response out.

Everything above this layer -- extraction, retrieval re-ranking, the agent --
depends on :class:`LLMClient` and never on a provider SDK. That is what lets
the whole project run offline against :class:`~doculens.llm.mock.MockLLM`, and
what makes "tests pass with no network and no API key" achievable rather than
aspirational.

The response is deliberately wide. A caller that only wants text can read
``text``, but the fields that make a run auditable -- which model answered, how
many tokens it cost, whether the answer came from cache -- are carried on every
response rather than logged somewhere and lost. The project rule that every
result is labelled with the model that produced it needs them at hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["system", "user", "assistant"]


class LLMError(RuntimeError):
    """Base class for every failure this package raises."""


class LLMConfigError(LLMError):
    """Raised when the configuration cannot produce a usable client."""


class LLMTransportError(LLMError):
    """Raised when the provider could not be reached or returned nonsense."""


class LLMRateLimitError(LLMError):
    """Raised when the provider rate-limited us and retries were exhausted."""


class LLMBudgetExceededError(LLMError):
    """Raised when a configured daily budget would be exceeded.

    This is a hard stop, never a warning. The budget exists so that a loop left
    running overnight cannot spend a free tier; continuing past it, even with a
    log line, would defeat the point.
    """


class LLMValidationError(LLMError):
    """Raised when the model's output does not match the requested schema.

    Carries the raw text so the caller can see what actually came back, which
    is usually more informative than the validation error alone.

    Attributes:
        raw_text: The model output that failed validation.
        attempts: How many attempts were made before giving up.
    """

    def __init__(self, message: str, raw_text: str = "", attempts: int = 0) -> None:
        super().__init__(message)
        self.raw_text = raw_text
        self.attempts = attempts


class Message(BaseModel):
    """One chat message.

    Attributes:
        role: Who the message is from.
        content: The message text.
    """

    model_config = ConfigDict(frozen=True)

    role: Role
    content: str


def system(content: str) -> Message:
    """Return a system message.

    Args:
        content: Message text.

    Returns:
        The message.
    """
    return Message(role="system", content=content)


def user(content: str) -> Message:
    """Return a user message.

    Args:
        content: Message text.

    Returns:
        The message.
    """
    return Message(role="user", content=content)


def assistant(content: str) -> Message:
    """Return an assistant message.

    Args:
        content: Message text.

    Returns:
        The message.
    """
    return Message(role="assistant", content=content)


class Usage(BaseModel):
    """Token accounting for one call or one run.

    Attributes:
        prompt_tokens: Tokens in the request.
        completion_tokens: Tokens in the response.
        requests: Number of provider requests, excluding cache hits.
        cached_requests: Number of calls served from the on-disk cache.
        cost_usd: Estimated cost, or ``None`` when no price is configured.
            Never guessed: a provider with no configured price reports
            ``None`` rather than zero, because zero reads as "free" and a
            missing price is not the same thing.
    """

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    cached_requests: int = 0
    cost_usd: float | None = None

    @property
    def total_tokens(self) -> int:
        """Return prompt plus completion tokens."""
        return self.prompt_tokens + self.completion_tokens

    def plus(self, other: Usage) -> Usage:
        """Return the sum of two usage records.

        Args:
            other: Usage to add.

        Returns:
            A new combined record. Cost is ``None`` unless at least one side
            has a price, in which case the known parts are summed.
        """
        if self.cost_usd is None and other.cost_usd is None:
            cost = None
        else:
            cost = (self.cost_usd or 0.0) + (other.cost_usd or 0.0)
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            requests=self.requests + other.requests,
            cached_requests=self.cached_requests + other.cached_requests,
            cost_usd=cost,
        )


class LLMResponse(BaseModel):
    """One completion, with everything needed to audit it.

    Attributes:
        text: The raw text the model returned.
        parsed: The validated object when a schema was requested, else
            ``None``.
        provider: Provider name, for example ``openai_compatible``.
        model: Model identifier as the provider reported or was asked for.
        usage: Token accounting for this call.
        latency_ms: Wall-clock time for the call, including retries. Zero-ish
            for a cache hit, which is why ``cached`` exists rather than
            inferring it from the timing.
        cached: Whether this response came from the on-disk cache.
        attempts: Provider requests made, including validation retries.
        finish_reason: Provider's stop reason when it reports one.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    text: str
    parsed: Any = None
    provider: str = "unknown"
    model: str = "unknown"
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    cached: bool = False
    attempts: int = 1
    finish_reason: str | None = None

    def label(self) -> str:
        """Return a short provider/model label to attach to a result row.

        Returns:
            A string such as ``openai_compatible:llama-3.1-8b-instant``.
        """
        return f"{self.provider}:{self.model}"


@runtime_checkable
class LLMClient(Protocol):
    """Structural type of a chat completion client.

    Implementations must be safe to call with no network when they are the
    mock, and must never raise a bare provider exception: everything is
    translated into an :class:`LLMError` subclass so callers can handle
    failures without importing a provider SDK.
    """

    provider: str
    model: str

    def complete(
        self,
        messages: Sequence[Message],
        schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        """Complete a conversation.

        Args:
            messages: The conversation so far.
            schema: Optional Pydantic model the response must validate
                against. When given, :attr:`LLMResponse.parsed` holds the
                validated instance.
            **opts: Per-call overrides such as ``temperature``, ``max_tokens``
                or ``bypass_cache``.

        Returns:
            The completion.

        Raises:
            LLMError: On any failure, including validation and budget stops.
        """
        ...

    def usage(self) -> Usage:
        """Return the usage aggregated over this client's lifetime."""
        ...

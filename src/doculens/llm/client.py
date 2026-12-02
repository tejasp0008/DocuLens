"""The machinery every provider shares: cache, limits, retry, validation.

A provider implementation only has to answer one question -- given messages and
options, what did the model say -- as :meth:`BaseLLMClient._request`. Caching,
rate limiting, daily budgets, backoff and schema validation are the same for
all of them and live here, so a second provider cannot accidentally ship
without a budget check.

Order of operations for one call, which matters:

1. **Cache** first, before any limiter or budget. A cache hit must cost
   nothing: charging a repeat call against the day's quota would make
   re-running an evaluation as expensive as running it, which is the thing the
   cache exists to prevent.
2. **Budget** next, so an over-budget call fails before it waits.
3. **Rate limiter**, which waits rather than failing.
4. **Request**, with retries on 429 and 5xx.
5. **Validation**, with exactly one corrective retry.
"""

from __future__ import annotations

import logging
import random
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from doculens.llm.base import (
    LLMError,
    LLMRateLimitError,
    LLMResponse,
    LLMValidationError,
    Message,
    Usage,
    user,
)
from doculens.llm.cache import ResponseCache, cache_key
from doculens.llm.limits import DailyBudget, SlidingWindowLimiter, estimate_tokens
from doculens.privacy import preview

logger = logging.getLogger(__name__)

_CACHED_OPTION_KEYS = ("temperature", "max_tokens", "top_p", "seed", "structured_mode")
"""Options that change the answer and therefore belong in the cache key."""


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with jitter.

    Attributes:
        max_attempts: Total attempts, including the first.
        base_delay_s: Delay before the second attempt.
        max_delay_s: Ceiling on any single delay.
        jitter: Fraction of the delay to randomise, in ``[0, 1]``. Jitter
            matters because several workers retrying in lockstep reproduce the
            burst that caused the 429 in the first place.
    """

    max_attempts: int = 5
    base_delay_s: float = 0.5
    max_delay_s: float = 30.0
    jitter: float = 0.3

    def delay_for(self, attempt: int, retry_after_s: float | None, rng: random.Random) -> float:
        """Return how long to wait before the next attempt.

        A server-sent ``Retry-After`` always wins: the provider knows when its
        own window reopens, and guessing shorter just burns another request.

        Args:
            attempt: Attempt number that just failed, counting from 1.
            retry_after_s: The server's hint, if any.
            rng: Seeded random source for the jitter.

        Returns:
            Seconds to wait.
        """
        if retry_after_s is not None and retry_after_s >= 0:
            return min(retry_after_s, self.max_delay_s)
        delay = min(self.base_delay_s * (2 ** (attempt - 1)), self.max_delay_s)
        if self.jitter > 0:
            delay *= 1.0 + rng.uniform(-self.jitter, self.jitter)
        return max(0.0, delay)


@dataclass(frozen=True)
class RawCompletion:
    """What a provider returned, before validation.

    Attributes:
        text: The model's text.
        prompt_tokens: Tokens the provider charged for the prompt.
        completion_tokens: Tokens the provider charged for the completion.
        model: Model the provider says answered.
        finish_reason: Provider stop reason, if reported.
    """

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    finish_reason: str | None = None


class BaseLLMClient(ABC):
    """Shared implementation of :class:`~doculens.llm.base.LLMClient`."""

    provider: str = "base"

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        cache: ResponseCache | None = None,
        limiter: SlidingWindowLimiter | None = None,
        budget: DailyBudget | None = None,
        retry: RetryPolicy | None = None,
        sleep: Any = time.sleep,
        seed: int = 42,
    ) -> None:
        """Initialise the shared machinery.

        Args:
            model: Model identifier.
            temperature: Default sampling temperature.
            max_tokens: Default completion limit.
            cache: Response cache; a disabled cache if omitted.
            limiter: Rate limiter; unlimited if omitted.
            budget: Daily budget; unlimited if omitted.
            retry: Retry policy; the default policy if omitted.
            sleep: Sleep function, injected for testing.
            seed: Seed for jitter, so backoff is reproducible in tests.
        """
        self.model = model
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self._cache = cache or ResponseCache(Path(".llm-cache"), enabled=False)
        self._limiter = limiter or SlidingWindowLimiter()
        self._budget = budget or DailyBudget()
        self._retry = retry or RetryPolicy()
        self._sleep = sleep
        self._rng = random.Random(seed)
        self._usage = Usage()

    # ------------------------------------------------------------ provider

    @abstractmethod
    def _request(
        self,
        messages: Sequence[Message],
        options: dict[str, Any],
        schema: type[BaseModel] | None,
    ) -> RawCompletion:
        """Send one request to the provider.

        Args:
            messages: The conversation.
            options: Resolved sampling options.
            schema: Requested schema, so a provider can use native JSON mode.

        Returns:
            What the model said.

        Raises:
            LLMError: On transport or provider failure. Retryable failures must
                be raised as :class:`LLMRateLimitError` so backoff applies.
        """

    # --------------------------------------------------------------- public

    def usage(self) -> Usage:
        """Return usage aggregated over this client's lifetime."""
        return self._usage

    def budget_status(self):
        """Return the current daily budget snapshot."""
        return self._budget.snapshot()

    def complete(
        self,
        messages: Sequence[Message],
        schema: type[BaseModel] | None = None,
        **opts: Any,
    ) -> LLMResponse:
        """Complete a conversation. See :meth:`LLMClient.complete`.

        Args:
            messages: The conversation so far.
            schema: Optional Pydantic model to validate against.
            **opts: Per-call overrides, plus ``bypass_cache``.

        Returns:
            The completion.

        Raises:
            LLMValidationError: If the output does not match ``schema`` after
                one corrective retry.
            LLMBudgetExceededError: If the daily budget is spent.
            LLMError: On any other failure.
        """
        bypass = bool(opts.pop("bypass_cache", False))
        options = self._resolve_options(opts)
        conversation = list(messages)
        wire = [m.model_dump() for m in conversation]
        key = cache_key(
            self.provider,
            self.model,
            wire,
            schema.__name__ if schema else None,
            {k: options.get(k) for k in _CACHED_OPTION_KEYS if k in options},
        )

        if not bypass:
            hit = self._cache.get(key)
            if hit is not None:
                logger.debug("cache hit %s for %s:%s", key[:12], self.provider, self.model)
                return self._from_cache(hit, schema)

        started = time.perf_counter()
        attempts = 0
        raw: RawCompletion | None = None
        validation_error: str | None = None

        # One corrective retry on invalid structured output, as configured.
        for structured_attempt in range(2):
            if validation_error is not None:
                conversation = [
                    *conversation,
                    user(
                        "Your previous reply did not match the required JSON schema.\n"
                        f"Validation error:\n{validation_error}\n\n"
                        "Reply again with JSON only, matching the schema exactly. "
                        "Do not explain, and do not wrap the JSON in code fences."
                    ),
                ]
            raw = self._request_with_retries(conversation, options, schema)
            attempts += 1
            if schema is None:
                break
            try:
                parsed = self._validate(raw.text, schema)
            except ValidationError as exc:
                validation_error = str(exc)
                logger.warning(
                    "structured output failed validation on attempt %d/%d: %s",
                    structured_attempt + 1,
                    2,
                    preview(raw.text, 200),
                )
                continue
            return self._finish(key, raw, parsed, started, attempts)
        if schema is not None:
            raise LLMValidationError(
                f"{self.provider}:{self.model} did not return output matching "
                f"{schema.__name__} after {attempts} attempts: {validation_error}",
                raw_text=raw.text if raw else "",
                attempts=attempts,
            )
        assert raw is not None  # noqa: S101 - loop always assigns before break
        return self._finish(key, raw, None, started, attempts)

    # -------------------------------------------------------------- helpers

    def _resolve_options(self, opts: dict[str, Any]) -> dict[str, Any]:
        """Merge per-call options over the client defaults.

        Args:
            opts: Per-call overrides.

        Returns:
            The resolved options.
        """
        resolved: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        resolved.update({k: v for k, v in opts.items() if v is not None})
        return resolved

    def _request_with_retries(
        self,
        messages: Sequence[Message],
        options: dict[str, Any],
        schema: type[BaseModel] | None,
    ) -> RawCompletion:
        """Call the provider, retrying retryable failures with backoff.

        Args:
            messages: The conversation.
            options: Resolved options.
            schema: Requested schema.

        Returns:
            The provider's completion.

        Raises:
            LLMRateLimitError: If every attempt was rate-limited.
            LLMError: On a non-retryable failure.
        """
        estimated = sum(estimate_tokens(m.content) for m in messages) + int(
            options.get("max_tokens", self.max_tokens)
        )
        last: LLMError | None = None
        for attempt in range(1, self._retry.max_attempts + 1):
            self._budget.check(estimated)
            self._limiter.acquire(estimated)
            try:
                raw = self._request(messages, options, schema)
            except LLMRateLimitError as exc:
                last = exc
                retry_after = getattr(exc, "retry_after_s", None)
                if attempt == self._retry.max_attempts:
                    break
                delay = self._retry.delay_for(attempt, retry_after, self._rng)
                logger.warning(
                    "%s:%s attempt %d/%d failed (%s); retrying in %.2fs",
                    self.provider,
                    self.model,
                    attempt,
                    self._retry.max_attempts,
                    exc,
                    delay,
                )
                self._sleep(delay)
                continue
            actual = raw.prompt_tokens + raw.completion_tokens
            self._limiter.record_actual(max(0, actual - estimated))
            self._budget.record(actual or estimated)
            return raw
        raise LLMRateLimitError(
            f"{self.provider}:{self.model} still failing after "
            f"{self._retry.max_attempts} attempts: {last}"
        )

    @staticmethod
    def _validate(text: str, schema: type[BaseModel]) -> BaseModel:
        """Validate model output against a schema.

        Args:
            text: The model's text.
            schema: The expected model.

        Returns:
            The validated instance.

        Raises:
            ValidationError: If the text is not valid for the schema.
        """
        return schema.model_validate_json(_strip_json_fences(text))

    def _finish(
        self,
        key: str,
        raw: RawCompletion,
        parsed: BaseModel | None,
        started: float,
        attempts: int,
    ) -> LLMResponse:
        """Record usage, cache the result and build the response.

        Args:
            key: Cache key.
            raw: The provider's completion.
            parsed: The validated object, if a schema was requested.
            started: ``perf_counter`` value from before the call.
            attempts: Provider requests made.

        Returns:
            The response.
        """
        latency_ms = (time.perf_counter() - started) * 1000.0
        call_usage = Usage(
            prompt_tokens=raw.prompt_tokens,
            completion_tokens=raw.completion_tokens,
            requests=attempts,
        )
        self._usage = self._usage.plus(call_usage)
        self._cache.put(
            key,
            {
                "text": raw.text,
                "provider": self.provider,
                "model": raw.model or self.model,
                "prompt_tokens": raw.prompt_tokens,
                "completion_tokens": raw.completion_tokens,
                "finish_reason": raw.finish_reason,
            },
        )
        return LLMResponse(
            text=raw.text,
            parsed=parsed,
            provider=self.provider,
            model=raw.model or self.model,
            usage=call_usage,
            latency_ms=latency_ms,
            cached=False,
            attempts=attempts,
            finish_reason=raw.finish_reason,
        )

    def _from_cache(self, payload: dict[str, Any], schema: type[BaseModel] | None) -> LLMResponse:
        """Build a response from a cached payload.

        Args:
            payload: The stored entry.
            schema: Requested schema, re-validated so a cached answer cannot
                bypass the contract a fresh one must meet.

        Returns:
            The response, with ``cached`` set.

        Raises:
            LLMValidationError: If the cached text no longer validates, which
                happens when a schema changes under an old cache entry.
        """
        text = str(payload.get("text", ""))
        parsed: BaseModel | None = None
        if schema is not None:
            try:
                parsed = self._validate(text, schema)
            except ValidationError as exc:
                raise LLMValidationError(
                    f"cached response no longer matches {schema.__name__}; "
                    f"re-run with bypass_cache=True to refresh it: {exc}",
                    raw_text=text,
                    attempts=0,
                ) from exc
        cached_usage = Usage(cached_requests=1)
        self._usage = self._usage.plus(cached_usage)
        return LLMResponse(
            text=text,
            parsed=parsed,
            provider=str(payload.get("provider", self.provider)),
            model=str(payload.get("model", self.model)),
            usage=cached_usage,
            latency_ms=0.0,
            cached=True,
            attempts=0,
            finish_reason=payload.get("finish_reason"),
        )


def _strip_json_fences(text: str) -> str:
    """Remove markdown code fences a model wrapped its JSON in.

    Models asked for JSON frequently return it inside ```json fences even when
    told not to. Treating that as a validation failure would spend a retry on a
    formatting quirk rather than a real problem.

    Args:
        text: Raw model output.

    Returns:
        The text with surrounding fences removed.
    """
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if len(lines) >= 2:
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
    return "\n".join(lines).strip()

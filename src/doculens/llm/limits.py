"""Rate limiting and daily budgets, so a free tier cannot be spent by accident.

Two mechanisms with different jobs:

* :class:`SlidingWindowLimiter` smooths bursts inside a minute. It *waits*,
  because a request that is merely early should be delayed, not failed.
* :class:`DailyBudget` enforces a per-day ceiling. It *raises*, because a
  budget that is out is out: sleeping until midnight is not a sensible thing
  for a library to do on a caller's behalf, and continuing past the ceiling
  with a warning would defeat the point of having one.

The clock and the sleep function are injected so the tests can run a day's
worth of traffic in microseconds without any real waiting. Nothing here calls
``time.sleep`` directly.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from doculens.llm.base import LLMBudgetExceededError

logger = logging.getLogger(__name__)

Clock = Callable[[], float]
Sleeper = Callable[[float], None]

_WINDOW_S = 60.0


@dataclass
class SlidingWindowLimiter:
    """Limits requests and tokens over a rolling sixty-second window.

    A fixed per-minute counter lets a caller fire the whole minute's quota in
    the last second of one window and again in the first second of the next,
    which is exactly the burst a provider rate-limits. A rolling window costs
    one deque and does not have that edge.

    Attributes:
        requests_per_minute: Maximum requests in any sixty-second window. Zero
            disables the request limit.
        tokens_per_minute: Maximum tokens in any sixty-second window. Zero
            disables the token limit.
        now: Monotonic clock, injected for testing.
        sleep: Sleep function, injected for testing.
    """

    requests_per_minute: int = 0
    tokens_per_minute: int = 0
    now: Clock = time.monotonic
    sleep: Sleeper = time.sleep
    _requests: deque[float] = field(default_factory=deque, repr=False)
    _tokens: deque[tuple[float, int]] = field(default_factory=deque, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _evict(self, cutoff: float) -> None:
        """Drop entries older than the window.

        Args:
            cutoff: Timestamp before which entries no longer count.
        """
        while self._requests and self._requests[0] <= cutoff:
            self._requests.popleft()
        while self._tokens and self._tokens[0][0] <= cutoff:
            self._tokens.popleft()

    def _wait_for(self, estimated_tokens: int) -> float:
        """Return how long to wait before a call may proceed.

        Args:
            estimated_tokens: Tokens the imminent call is expected to use.

        Returns:
            Seconds to wait; zero when the call may proceed now.
        """
        current = self.now()
        self._evict(current - _WINDOW_S)
        waits = [0.0]
        if self.requests_per_minute > 0 and len(self._requests) >= self.requests_per_minute:
            oldest = self._requests[0]
            waits.append(oldest + _WINDOW_S - current)
        if self.tokens_per_minute > 0 and estimated_tokens > 0:
            used = sum(count for _, count in self._tokens)
            if used + estimated_tokens > self.tokens_per_minute:
                # Wait until enough of the oldest tokens age out.
                needed = used + estimated_tokens - self.tokens_per_minute
                released = 0
                for stamp, count in self._tokens:
                    released += count
                    if released >= needed:
                        waits.append(stamp + _WINDOW_S - current)
                        break
                else:
                    # Even an empty window cannot fit this call; let it through
                    # rather than block forever, and say so. The provider's own
                    # limit will reject it if it really is too large.
                    logger.warning(
                        "a single call estimated at %d tokens exceeds the %d tokens-per-minute "
                        "limit; sending it anyway",
                        estimated_tokens,
                        self.tokens_per_minute,
                    )
        return max(waits)

    def acquire(self, estimated_tokens: int = 0) -> float:
        """Block until a call may proceed, then record it.

        Args:
            estimated_tokens: Tokens the imminent call is expected to use.

        Returns:
            Seconds actually waited, for logging and tests.
        """
        with self._lock:
            waited = 0.0
            while (delay := self._wait_for(estimated_tokens)) > 0:
                self.sleep(delay)
                waited += delay
            stamp = self.now()
            self._requests.append(stamp)
            if estimated_tokens > 0:
                self._tokens.append((stamp, estimated_tokens))
            return waited

    def record_actual(self, tokens: int) -> None:
        """Correct the token window once the real usage is known.

        Args:
            tokens: Tokens the completed call actually used.
        """
        if tokens <= 0:
            return
        with self._lock:
            self._tokens.append((self.now(), tokens))


def _today() -> str:
    """Return today's UTC date as ``YYYY-MM-DD``.

    UTC rather than local time because provider quotas reset on their clock,
    not the developer's, and because a local-time rollover makes a budget file
    behave differently depending on who is running it.

    Returns:
        The current UTC date.
    """
    return datetime.now(UTC).date().isoformat()


@dataclass
class DailyBudget:
    """A per-day request and token ceiling, persisted across processes.

    The state lives in a small JSON file so that the budget survives a crash or
    a restart. Without persistence a script relaunched in a loop would reset
    its own budget every time, which is the exact failure the budget exists to
    prevent.

    Attributes:
        requests_per_day: Maximum requests per UTC day. Zero disables.
        tokens_per_day: Maximum tokens per UTC day. Zero disables.
        state_path: JSON file holding the running totals.
        today: Function returning the current UTC date, injected for testing.
    """

    requests_per_day: int = 0
    tokens_per_day: int = 0
    state_path: Path | None = None
    today: Callable[[], str] = _today
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def _load(self) -> dict[str, int | str]:
        """Read the persisted totals, resetting them on a new day.

        Returns:
            A mapping with ``date``, ``requests`` and ``tokens``.
        """
        current = self.today()
        blank: dict[str, int | str] = {"date": current, "requests": 0, "tokens": 0}
        if self.state_path is None or not self.state_path.is_file():
            return blank
        try:
            stored = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning(
                "budget file %s unreadable (%s); starting a fresh day", self.state_path, exc
            )
            return blank
        if not isinstance(stored, dict) or stored.get("date") != current:
            return blank
        return {
            "date": current,
            "requests": int(stored.get("requests", 0)),
            "tokens": int(stored.get("tokens", 0)),
        }

    def _save(self, state: dict[str, int | str]) -> None:
        """Persist the totals.

        Args:
            state: The mapping to write.
        """
        if self.state_path is None:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        except OSError as exc:  # pragma: no cover - disk failure
            logger.warning("could not persist budget to %s: %s", self.state_path, exc)

    def snapshot(self) -> BudgetStatus:
        """Return the current day's usage and what remains.

        Returns:
            The status.
        """
        with self._lock:
            state = self._load()
        return BudgetStatus(
            date=str(state["date"]),
            requests_used=int(state["requests"]),
            tokens_used=int(state["tokens"]),
            requests_per_day=self.requests_per_day,
            tokens_per_day=self.tokens_per_day,
        )

    def check(self, estimated_tokens: int = 0) -> None:
        """Raise if the next call would exceed the day's budget.

        Args:
            estimated_tokens: Tokens the imminent call is expected to use.

        Raises:
            LLMBudgetExceededError: If the request or token ceiling is reached.
        """
        with self._lock:
            state = self._load()
            requests = int(state["requests"])
            tokens = int(state["tokens"])
        if self.requests_per_day > 0 and requests >= self.requests_per_day:
            raise LLMBudgetExceededError(
                f"daily request budget spent: {requests}/{self.requests_per_day} requests used "
                f"on {state['date']} (UTC). Raise llm.limits.requests_per_day, or wait for the "
                f"quota to reset."
            )
        if self.tokens_per_day > 0 and tokens + estimated_tokens > self.tokens_per_day:
            raise LLMBudgetExceededError(
                f"daily token budget spent: {tokens}/{self.tokens_per_day} tokens used on "
                f"{state['date']} (UTC), and this call needs about {estimated_tokens} more. "
                f"Raise llm.limits.tokens_per_day, or wait for the quota to reset."
            )

    def record(self, tokens: int, requests: int = 1) -> None:
        """Add a completed call to the day's totals.

        Args:
            tokens: Tokens the call used.
            requests: Requests the call made.
        """
        with self._lock:
            state = self._load()
            state["requests"] = int(state["requests"]) + max(0, requests)
            state["tokens"] = int(state["tokens"]) + max(0, tokens)
            self._save(state)


@dataclass(frozen=True)
class BudgetStatus:
    """A snapshot of one day's budget consumption.

    Attributes:
        date: The UTC day these totals belong to.
        requests_used: Requests made today.
        tokens_used: Tokens used today.
        requests_per_day: The configured request ceiling, 0 if unlimited.
        tokens_per_day: The configured token ceiling, 0 if unlimited.
    """

    date: str
    requests_used: int
    tokens_used: int
    requests_per_day: int
    tokens_per_day: int

    @property
    def requests_remaining(self) -> int | None:
        """Return remaining requests, or ``None`` when unlimited."""
        if self.requests_per_day <= 0:
            return None
        return max(0, self.requests_per_day - self.requests_used)

    @property
    def tokens_remaining(self) -> int | None:
        """Return remaining tokens, or ``None`` when unlimited."""
        if self.tokens_per_day <= 0:
            return None
        return max(0, self.tokens_per_day - self.tokens_used)

    def describe(self) -> str:
        """Return a one-line human-readable summary.

        Returns:
            A string such as ``980/1000 requests, 198500/200000 tokens left``.
        """
        parts = []
        if self.requests_remaining is not None:
            parts.append(f"{self.requests_remaining}/{self.requests_per_day} requests left")
        if self.tokens_remaining is not None:
            parts.append(f"{self.tokens_remaining}/{self.tokens_per_day} tokens left")
        return ", ".join(parts) if parts else "no daily limits configured"


def estimate_tokens(text: str) -> int:
    """Estimate a token count from character length.

    A rough four-characters-per-token heuristic. It is used only to decide
    whether to *wait* before a call, never to report usage: reported usage
    always comes from the provider. Over-estimating costs a little latency;
    under-estimating risks a 429, which the retry layer then handles.

    Args:
        text: Text to estimate.

    Returns:
        An estimated token count, at least 1 for non-empty text.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)

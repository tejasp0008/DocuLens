"""Rate limiting and daily budgets, driven by a fake clock.

Nothing here sleeps. The limiter takes its clock and its sleep function as
parameters precisely so a minute of traffic can be replayed in microseconds;
a test that actually waited would either be slow or would test a shorter
window than the one that ships.
"""

from __future__ import annotations

import json

import pytest

from doculens.llm.base import LLMBudgetExceededError
from doculens.llm.limits import (
    DailyBudget,
    SlidingWindowLimiter,
    estimate_tokens,
)


class FakeClock:
    """A clock that only advances when something sleeps on it."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock():
    return FakeClock()


# --------------------------------------------------------------- requests


def test_requests_under_the_limit_never_wait(clock):
    limiter = SlidingWindowLimiter(requests_per_minute=5, now=clock, sleep=clock.sleep)
    for _ in range(5):
        assert limiter.acquire() == 0.0
    assert clock.slept == []


def test_the_sixth_request_waits_for_the_window_to_roll(clock):
    limiter = SlidingWindowLimiter(requests_per_minute=5, now=clock, sleep=clock.sleep)
    for _ in range(5):
        limiter.acquire()
    clock.now += 10.0

    waited = limiter.acquire()

    # The oldest request was at t=1000, so the window frees at t=1060.
    assert waited == pytest.approx(50.0)
    assert clock.now == pytest.approx(1060.0)


def test_requests_resume_freely_once_the_window_has_passed(clock):
    limiter = SlidingWindowLimiter(requests_per_minute=3, now=clock, sleep=clock.sleep)
    for _ in range(3):
        limiter.acquire()
    clock.now += 61.0

    for _ in range(3):
        assert limiter.acquire() == 0.0


def test_a_rolling_window_prevents_the_burst_a_fixed_window_allows(clock):
    """The reason for a rolling window rather than a per-minute counter.

    A fixed counter lets a caller spend the whole quota at the end of one
    minute and again at the start of the next: a 2x burst against the
    provider. Here the second batch is forced to wait.
    """
    limiter = SlidingWindowLimiter(requests_per_minute=3, now=clock, sleep=clock.sleep)
    clock.now += 59.0
    for _ in range(3):
        limiter.acquire()
    clock.now += 2.0  # a new "minute" by a fixed-window reckoning

    assert limiter.acquire() > 0.0


# ----------------------------------------------------------------- tokens


def test_token_limit_delays_a_call_that_would_exceed_it(clock):
    limiter = SlidingWindowLimiter(tokens_per_minute=1000, now=clock, sleep=clock.sleep)
    limiter.acquire(900)

    waited = limiter.acquire(200)

    assert waited > 0.0


def test_token_limit_allows_calls_that_fit(clock):
    limiter = SlidingWindowLimiter(tokens_per_minute=1000, now=clock, sleep=clock.sleep)
    assert limiter.acquire(400) == 0.0
    assert limiter.acquire(400) == 0.0
    assert clock.slept == []


def test_an_oversized_single_call_is_let_through_rather_than_deadlocking(clock):
    """No amount of waiting makes a too-large call fit, so it is sent.

    Blocking forever would be worse than letting the provider reject it.
    """
    limiter = SlidingWindowLimiter(tokens_per_minute=100, now=clock, sleep=clock.sleep)
    assert limiter.acquire(5000) == 0.0


def test_zero_means_unlimited(clock):
    limiter = SlidingWindowLimiter(
        requests_per_minute=0, tokens_per_minute=0, now=clock, sleep=clock.sleep
    )
    for _ in range(100):
        assert limiter.acquire(10_000) == 0.0


def test_actual_usage_is_folded_back_into_the_window(clock):
    limiter = SlidingWindowLimiter(tokens_per_minute=1000, now=clock, sleep=clock.sleep)
    limiter.acquire(100)
    limiter.record_actual(850)

    assert limiter.acquire(100) > 0.0


# ----------------------------------------------------------------- budget


def test_budget_allows_calls_under_the_ceiling(tmp_path):
    budget = DailyBudget(requests_per_day=10, tokens_per_day=1000, state_path=tmp_path / "b.json")
    budget.check(100)
    budget.record(100)
    assert budget.snapshot().requests_used == 1
    assert budget.snapshot().tokens_remaining == 900


def test_budget_hard_stops_on_requests(tmp_path):
    budget = DailyBudget(requests_per_day=2, state_path=tmp_path / "b.json")
    budget.record(0)
    budget.record(0)

    with pytest.raises(LLMBudgetExceededError, match="daily request budget spent"):
        budget.check()


def test_budget_hard_stops_on_tokens(tmp_path):
    budget = DailyBudget(tokens_per_day=500, state_path=tmp_path / "b.json")
    budget.record(450)

    with pytest.raises(LLMBudgetExceededError, match="daily token budget spent"):
        budget.check(100)


def test_the_budget_error_says_how_to_proceed(tmp_path):
    budget = DailyBudget(requests_per_day=1, state_path=tmp_path / "b.json")
    budget.record(0)
    with pytest.raises(LLMBudgetExceededError) as caught:
        budget.check()
    message = str(caught.value)
    assert "requests_per_day" in message
    assert "reset" in message


def test_budget_persists_across_instances(tmp_path):
    """The point of persisting: a relaunched script cannot reset its own quota."""
    path = tmp_path / "b.json"
    DailyBudget(requests_per_day=5, state_path=path).record(120)

    reopened = DailyBudget(requests_per_day=5, state_path=path)

    assert reopened.snapshot().requests_used == 1
    assert reopened.snapshot().tokens_used == 120


def test_budget_resets_on_a_new_day(tmp_path):
    path = tmp_path / "b.json"
    day_one = DailyBudget(requests_per_day=2, state_path=path, today=lambda: "2026-01-01")
    day_one.record(0)
    day_one.record(0)
    with pytest.raises(LLMBudgetExceededError):
        day_one.check()

    day_two = DailyBudget(requests_per_day=2, state_path=path, today=lambda: "2026-01-02")

    day_two.check()
    assert day_two.snapshot().requests_used == 0


def test_a_corrupt_budget_file_starts_a_fresh_day_rather_than_crashing(tmp_path):
    path = tmp_path / "b.json"
    path.write_text("{not json", encoding="utf-8")
    budget = DailyBudget(requests_per_day=5, state_path=path)

    budget.check()

    assert budget.snapshot().requests_used == 0


def test_budget_state_is_readable_json(tmp_path):
    path = tmp_path / "b.json"
    DailyBudget(requests_per_day=5, state_path=path).record(42)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["tokens"] == 42
    assert stored["requests"] == 1


def test_zero_budget_means_unlimited(tmp_path):
    budget = DailyBudget(requests_per_day=0, tokens_per_day=0, state_path=tmp_path / "b.json")
    for _ in range(50):
        budget.check(10_000)
        budget.record(10_000)
    assert budget.snapshot().requests_remaining is None
    assert budget.snapshot().describe() == "no daily limits configured"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("", 0), ("abcd", 1), ("a" * 400, 100)],
)
def test_estimate_tokens(text, expected):
    assert estimate_tokens(text) == expected

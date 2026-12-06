"""The client machinery: cache, validation retry, backoff, budget, telemetry.

Every provider request here goes through a fake transport or the mock, so the
suite never touches a network and never needs a key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pytest
from pydantic import BaseModel, Field

from doculens.llm.base import (
    LLMBudgetExceededError,
    LLMRateLimitError,
    LLMTransportError,
    LLMValidationError,
    Usage,
    system,
    user,
)
from doculens.llm.cache import ResponseCache, cache_key
from doculens.llm.client import RetryPolicy
from doculens.llm.limits import DailyBudget, SlidingWindowLimiter
from doculens.llm.mock import MockLLM
from doculens.llm.openai_compatible import OpenAICompatibleClient
from doculens.llm.transport import HttpResponse


class Verdict(BaseModel):
    """A small schema for exercising the structured-output path."""

    decision: str
    confidence: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)


@dataclass
class FakeTransport:
    """A transport that replays queued responses and records requests."""

    responses: list[HttpResponse] = field(default_factory=list)
    requests: list[dict] = field(default_factory=list)

    def post_json(self, url, payload, headers, timeout_s):
        self.requests.append({"url": url, "payload": payload, "headers": headers})
        if not self.responses:
            raise AssertionError("FakeTransport ran out of queued responses")
        return self.responses.pop(0)


def chat_response(content: str, *, prompt_tokens: int = 11, completion_tokens: int = 7, model="m"):
    """Return a 200 response shaped like an OpenAI chat completion."""
    return HttpResponse(
        status=200,
        headers={},
        body=json.dumps(
            {
                "model": model,
                "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                },
            }
        ),
    )


def build_client(transport, tmp_path, **kwargs):
    """Build an openai-compatible client wired to a fake transport."""
    options = {
        "model": "test-model",
        "base_url": "https://example.invalid/v1",
        "api_key": "test-key",
        "transport": transport,
        "cache": ResponseCache(tmp_path / "cache", enabled=False),
        "budget": DailyBudget(state_path=tmp_path / "budget.json"),
        "limiter": SlidingWindowLimiter(),
        "retry": RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=0.0),
        "sleep": lambda _: None,
    }
    options.update(kwargs)
    return OpenAICompatibleClient(**options)


MESSAGES = [system("be terse"), user("hello")]


# ------------------------------------------------------------------ mock


def test_the_mock_is_deterministic():
    first = MockLLM().complete(MESSAGES)
    second = MockLLM().complete(MESSAGES)
    assert first.text == second.text


def test_the_mock_varies_with_the_conversation():
    a = MockLLM().complete([user("question one")])
    b = MockLLM().complete([user("question two")])
    assert a.text != b.text


def test_the_mock_satisfies_a_requested_schema():
    response = MockLLM().complete(MESSAGES, schema=Verdict)
    assert isinstance(response.parsed, Verdict)
    assert 0.0 <= response.parsed.confidence <= 1.0


def test_the_mock_honours_fixtures():
    client = MockLLM(fixtures={"claim": "ESCALATE"})
    assert client.complete([user("about this claim")]).text == "ESCALATE"


def test_the_mock_reports_itself_as_the_model():
    response = MockLLM(model="mock-7").complete(MESSAGES)
    assert response.provider == "mock"
    assert response.label() == "mock:mock-7"


# ----------------------------------------------------------------- cache


def test_a_second_identical_call_is_served_from_cache(tmp_path):
    transport = FakeTransport([chat_response("hi")])
    client = build_client(
        transport, tmp_path, cache=ResponseCache(tmp_path / "cache", enabled=True)
    )

    first = client.complete(MESSAGES)
    second = client.complete(MESSAGES)

    assert first.cached is False
    assert second.cached is True
    assert second.text == "hi"
    assert len(transport.requests) == 1, "the cached call must not reach the provider"


def test_bypass_cache_forces_a_real_request(tmp_path):
    transport = FakeTransport([chat_response("one"), chat_response("two")])
    client = build_client(
        transport, tmp_path, cache=ResponseCache(tmp_path / "cache", enabled=True)
    )

    client.complete(MESSAGES)
    refreshed = client.complete(MESSAGES, bypass_cache=True)

    assert refreshed.cached is False
    assert refreshed.text == "two"
    assert len(transport.requests) == 2


def test_a_cache_hit_costs_no_budget(tmp_path):
    """Re-running an evaluation must not spend the day's quota twice."""
    budget = DailyBudget(requests_per_day=1, state_path=tmp_path / "budget.json")
    transport = FakeTransport([chat_response("hi")])
    client = build_client(
        transport,
        tmp_path,
        cache=ResponseCache(tmp_path / "cache", enabled=True),
        budget=budget,
    )

    client.complete(MESSAGES)
    assert budget.snapshot().requests_used == 1

    # The budget now allows nothing more, yet the cached call still succeeds.
    assert client.complete(MESSAGES).cached is True
    assert budget.snapshot().requests_used == 1


def test_different_prompts_do_not_collide(tmp_path):
    transport = FakeTransport([chat_response("a"), chat_response("b")])
    client = build_client(
        transport, tmp_path, cache=ResponseCache(tmp_path / "cache", enabled=True)
    )
    assert client.complete([user("first")]).text == "a"
    assert client.complete([user("second")]).text == "b"


def test_temperature_is_part_of_the_cache_key():
    base = cache_key("p", "m", [{"role": "user", "content": "x"}], None, {"temperature": 0.0})
    hotter = cache_key("p", "m", [{"role": "user", "content": "x"}], None, {"temperature": 0.9})
    assert base != hotter


def test_a_corrupt_cache_entry_is_treated_as_a_miss(tmp_path):
    cache = ResponseCache(tmp_path / "cache", enabled=True)
    cache.put("abc123", {"text": "fine"})
    stored = next((tmp_path / "cache").rglob("*.json"))
    stored.write_text("{truncated", encoding="utf-8")

    assert cache.get("abc123") is None
    assert not stored.exists(), "the unreadable entry should be removed"


# ------------------------------------------------------ structured output


def test_valid_structured_output_is_parsed(tmp_path):
    payload = json.dumps({"decision": "ACCEPT", "confidence": 0.9, "reasons": ["clean"]})
    client = build_client(FakeTransport([chat_response(payload)]), tmp_path)

    response = client.complete(MESSAGES, schema=Verdict)

    assert isinstance(response.parsed, Verdict)
    assert response.parsed.decision == "ACCEPT"


def test_json_wrapped_in_code_fences_is_accepted(tmp_path):
    """Models fence JSON even when told not to; that is formatting, not failure."""
    fenced = '```json\n{"decision": "REJECT", "confidence": 0.5}\n```'
    client = build_client(FakeTransport([chat_response(fenced)]), tmp_path)

    response = client.complete(MESSAGES, schema=Verdict)

    assert response.parsed.decision == "REJECT"
    assert response.attempts == 1, "a fenced reply must not cost a retry"


def test_invalid_structured_output_is_retried_once_then_succeeds(tmp_path):
    good = json.dumps({"decision": "ACCEPT", "confidence": 0.1})
    transport = FakeTransport([chat_response("not json at all"), chat_response(good)])
    client = build_client(transport, tmp_path)

    response = client.complete(MESSAGES, schema=Verdict)

    assert response.parsed.decision == "ACCEPT"
    assert response.attempts == 2
    # The retry must tell the model what was wrong with the first reply.
    retry_messages = transport.requests[1]["payload"]["messages"]
    assert any("did not match the required JSON schema" in m["content"] for m in retry_messages)


def test_invalid_structured_output_twice_raises(tmp_path):
    transport = FakeTransport([chat_response("nope"), chat_response("still nope")])
    client = build_client(transport, tmp_path)

    with pytest.raises(LLMValidationError) as caught:
        client.complete(MESSAGES, schema=Verdict)

    assert caught.value.attempts == 2
    assert caught.value.raw_text == "still nope"
    assert len(transport.requests) == 2, "exactly one corrective retry, not a loop"


def test_schema_violating_but_valid_json_also_retries(tmp_path):
    """Syntactically fine, semantically wrong: confidence is out of range."""
    bad = json.dumps({"decision": "ACCEPT", "confidence": 7.0})
    good = json.dumps({"decision": "ACCEPT", "confidence": 0.7})
    client = build_client(FakeTransport([chat_response(bad), chat_response(good)]), tmp_path)

    response = client.complete(MESSAGES, schema=Verdict)

    assert response.parsed.confidence == 0.7


def test_json_schema_mode_sends_the_schema_to_the_provider(tmp_path):
    payload = json.dumps({"decision": "ACCEPT", "confidence": 0.5})
    transport = FakeTransport([chat_response(payload)])
    client = build_client(transport, tmp_path, structured_mode="json_schema")

    client.complete(MESSAGES, schema=Verdict)

    sent = transport.requests[0]["payload"]["response_format"]
    assert sent["type"] == "json_schema"
    assert sent["json_schema"]["name"] == "Verdict"


def test_prompt_mode_falls_back_to_describing_the_schema(tmp_path):
    payload = json.dumps({"decision": "ACCEPT", "confidence": 0.5})
    transport = FakeTransport([chat_response(payload)])
    client = build_client(transport, tmp_path, structured_mode="prompt")

    client.complete(MESSAGES, schema=Verdict)

    sent = transport.requests[0]["payload"]
    assert "response_format" not in sent, "prompt mode must not claim provider support"
    assert "JSON Schema" in sent["messages"][-1]["content"]


# --------------------------------------------------------------- retries


def test_a_429_is_retried_and_then_succeeds(tmp_path):
    transport = FakeTransport(
        [HttpResponse(status=429, headers={"retry-after": "0"}), chat_response("recovered")]
    )
    client = build_client(transport, tmp_path)

    response = client.complete(MESSAGES)

    assert response.text == "recovered"
    assert len(transport.requests) == 2


def test_retries_are_exhausted_and_then_raise(tmp_path):
    transport = FakeTransport([HttpResponse(status=503) for _ in range(3)])
    client = build_client(transport, tmp_path)

    with pytest.raises(LLMRateLimitError, match="after 3 attempts"):
        client.complete(MESSAGES)

    assert len(transport.requests) == 3


def test_retry_after_is_honoured_over_the_backoff_curve(tmp_path):
    slept: list[float] = []
    transport = FakeTransport(
        [HttpResponse(status=429, headers={"retry-after": "7"}), chat_response("ok")]
    )
    client = build_client(
        transport,
        tmp_path,
        retry=RetryPolicy(max_attempts=3, base_delay_s=0.5, jitter=0.0),
        sleep=slept.append,
    )

    client.complete(MESSAGES)

    assert slept == [7.0], "the server's own hint should win over exponential backoff"


def test_groq_style_reset_headers_are_understood(tmp_path):
    slept: list[float] = []
    transport = FakeTransport(
        [
            HttpResponse(status=429, headers={"x-ratelimit-reset-tokens": "2.5s"}),
            chat_response("ok"),
        ]
    )
    client = build_client(transport, tmp_path, sleep=slept.append)

    client.complete(MESSAGES)

    assert slept == [2.5]


def test_backoff_grows_exponentially_without_a_server_hint(tmp_path):
    slept: list[float] = []
    transport = FakeTransport(
        [HttpResponse(status=500), HttpResponse(status=500), chat_response("ok")]
    )
    client = build_client(
        transport,
        tmp_path,
        retry=RetryPolicy(max_attempts=3, base_delay_s=1.0, jitter=0.0),
        sleep=slept.append,
    )

    client.complete(MESSAGES)

    assert slept == [1.0, 2.0]


def test_a_client_error_is_not_retried(tmp_path):
    transport = FakeTransport([HttpResponse(status=401, body='{"error":{"message":"bad key"}}')])
    client = build_client(transport, tmp_path)

    with pytest.raises(LLMTransportError, match="bad key"):
        client.complete(MESSAGES)

    assert len(transport.requests) == 1, "a bad key will not fix itself"


def test_mock_failures_exercise_backoff():
    client = MockLLM(
        failures=2,
        retry=RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=0.0),
        sleep=lambda _: None,
    )
    assert client.complete(MESSAGES).text.startswith("[mock reply")


# --------------------------------------------------------------- telemetry


def test_usage_is_reported_per_call_and_aggregated(tmp_path):
    transport = FakeTransport(
        [
            chat_response("a", prompt_tokens=10, completion_tokens=5),
            chat_response("b", prompt_tokens=20, completion_tokens=3),
        ]
    )
    client = build_client(transport, tmp_path)

    first = client.complete([user("one")])
    second = client.complete([user("two")])

    assert first.usage.total_tokens == 15
    assert second.usage.total_tokens == 23
    assert client.usage().total_tokens == 38
    assert client.usage().requests == 2


def test_cached_calls_are_counted_separately(tmp_path):
    transport = FakeTransport([chat_response("a")])
    client = build_client(
        transport, tmp_path, cache=ResponseCache(tmp_path / "cache", enabled=True)
    )
    client.complete(MESSAGES)
    client.complete(MESSAGES)

    assert client.usage().requests == 1
    assert client.usage().cached_requests == 1


def test_latency_and_model_are_recorded(tmp_path):
    client = build_client(FakeTransport([chat_response("x", model="served-model")]), tmp_path)
    response = client.complete(MESSAGES)
    assert response.model == "served-model"
    assert response.latency_ms >= 0.0
    assert response.label() == "openai_compatible:served-model"


def test_unknown_cost_is_none_not_zero():
    """A missing price must not read as 'free'."""
    assert Usage(prompt_tokens=10).cost_usd is None
    combined = Usage(cost_usd=None).plus(Usage(cost_usd=None))
    assert combined.cost_usd is None
    assert Usage(cost_usd=0.5).plus(Usage(cost_usd=None)).cost_usd == 0.5


# ---------------------------------------------------------------- budget


def test_the_budget_stops_calls_before_they_are_sent(tmp_path):
    budget = DailyBudget(requests_per_day=1, state_path=tmp_path / "budget.json")
    transport = FakeTransport([chat_response("a")])
    client = build_client(transport, tmp_path, budget=budget)

    client.complete([user("one")])
    with pytest.raises(LLMBudgetExceededError):
        client.complete([user("two")])

    assert len(transport.requests) == 1, "the over-budget call must not be sent"

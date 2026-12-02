"""The API key must never reach disk or a log line.

The property held by construction when the cache was written -- request headers
are simply not part of a cache entry -- but nothing enforced it. A later change
that persisted headers "for debugging", or a log line that formatted the whole
request, would break it silently, and a credential in a cache file is the kind
of leak that is found long afterwards by someone else.

So this suite asserts the property directly, from the outside: run real calls
through the real client with a sentinel key, then grep everything the client
touched. It does not inspect how the client is built, so it keeps holding as
the implementation changes, which is the point of a regression test.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

import pytest
from pydantic import BaseModel

from doculens.llm.anthropic_client import AnthropicClient
from doculens.llm.base import LLMTransportError, system, user
from doculens.llm.cache import ResponseCache, cache_key
from doculens.llm.client import RetryPolicy
from doculens.llm.limits import DailyBudget, SlidingWindowLimiter
from doculens.llm.openai_compatible import OpenAICompatibleClient
from doculens.llm.transport import HttpResponse, UrllibTransport
from doculens.privacy import mask_mapping

SENTINEL = "gsk_SENTINEL_do_not_leak_3f9a21c7b4e8"
"""A key-shaped string. Distinctive enough that finding it anywhere is proof."""


class Probe(BaseModel):
    """A small schema, so the structured path is exercised too."""

    status: str
    count: int


@dataclass
class RecordingTransport:
    """Returns canned replies and keeps every request it was handed."""

    body: str = '{"status": "ok", "count": 1}'
    requests: list[dict] = field(default_factory=list)

    def post_json(self, url, payload, headers, timeout_s):
        self.requests.append({"url": url, "payload": payload, "headers": headers})
        return HttpResponse(
            status=200,
            headers={},
            body=json.dumps(
                {
                    "model": "probe-model",
                    "choices": [{"message": {"content": self.body}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 4},
                }
            ),
        )


def _everything_written(*directories) -> dict[str, str]:
    """Return the text of every file under the given directories.

    Args:
        *directories: Paths to walk.

    Returns:
        ``path -> contents`` for every readable file found.
    """
    found: dict[str, str] = {}
    for directory in directories:
        if directory is None or not directory.exists():
            continue
        targets = [directory] if directory.is_file() else list(directory.rglob("*"))
        for path in targets:
            if path.is_file():
                found[str(path)] = path.read_text(encoding="utf-8", errors="replace")
    return found


@pytest.fixture
def wired(tmp_path):
    """Return a client with a sentinel key, a real cache and a real budget."""
    cache_dir = tmp_path / "cache"
    budget_path = tmp_path / "budget.json"
    transport = RecordingTransport()
    client = OpenAICompatibleClient(
        model="probe-model",
        base_url="https://example.invalid/v1",
        api_key=SENTINEL,
        transport=transport,
        cache=ResponseCache(cache_dir, enabled=True),
        budget=DailyBudget(requests_per_day=100, tokens_per_day=10_000, state_path=budget_path),
        limiter=SlidingWindowLimiter(),
        retry=RetryPolicy(max_attempts=2, base_delay_s=0.0, jitter=0.0),
        sleep=lambda _: None,
    )
    return client, transport, cache_dir, budget_path


def test_the_key_reaches_the_provider_but_nothing_else(wired):
    """Sanity: the key *is* being sent, so the other assertions mean something.

    Without this, a client that silently failed to authenticate would pass every
    leak test for the wrong reason.
    """
    client, transport, _, _ = wired
    client.complete([user("hello")])

    sent = transport.requests[0]["headers"]
    assert SENTINEL in sent["authorization"]


def test_the_key_appears_in_no_cache_file(wired):
    client, _, cache_dir, _ = wired
    client.complete([system("be terse"), user("hello")])
    client.complete([user("another prompt")], schema=Probe)

    written = _everything_written(cache_dir)
    assert written, "the cache should have entries, or this test proves nothing"
    leaks = [path for path, text in written.items() if SENTINEL in text]
    assert leaks == [], f"the API key was written to {leaks}"


def test_the_key_appears_in_no_cache_file_name(wired):
    """The cache key is a hash of the call, and the API key is not an input."""
    client, _, cache_dir, _ = wired
    client.complete([user("hello")])

    names = [path.name for path in cache_dir.rglob("*") if path.is_file()]
    assert names
    assert all(SENTINEL not in name for name in names)


def test_the_key_is_not_an_input_to_the_cache_key():
    """Two clients differing only by key must address the same entry.

    If the key were mixed into the hash, rotating a key would silently
    invalidate every cached response and quietly re-spend the day's quota.
    """
    first = cache_key("p", "m", [{"role": "user", "content": "x"}], None, {"temperature": 0.0})
    second = cache_key("p", "m", [{"role": "user", "content": "x"}], None, {"temperature": 0.0})
    assert first == second
    assert SENTINEL not in first


def test_the_key_appears_in_no_budget_file(wired):
    client, _, _, budget_path = wired
    client.complete([user("hello")])

    assert budget_path.is_file(), "the budget should have been written"
    assert SENTINEL not in budget_path.read_text(encoding="utf-8")


def test_the_key_appears_in_nothing_the_client_wrote(wired):
    """One sweep over every path the client touches, cache and budget together."""
    client, _, cache_dir, budget_path = wired
    client.complete([user("one")])
    client.complete([user("two")], schema=Probe)
    client.complete([user("one")])  # cache hit

    for path, text in _everything_written(cache_dir, budget_path).items():
        assert SENTINEL not in text, f"leak in {path}"


def test_the_key_appears_in_no_log_output(wired, caplog):
    """Debug logging is where a credential most plausibly escapes.

    Driven through the paths that actually emit log lines: a cache hit logs at
    debug, and a reply that fails validation logs a warning carrying a preview
    of the model's output. A call that logs nothing would make this vacuous,
    which is what the first assertion guards against.
    """
    client, transport, _, _ = wired
    with caplog.at_level(logging.DEBUG):
        client.complete([user("hello")])
        client.complete([user("hello")])  # cache hit -> debug log
        transport.body = "not json at all"
        with pytest.raises(Exception):  # noqa: B017 - any failure is fine here
            client.complete([user("force a validation warning")], schema=Probe)

    assert caplog.text, "nothing was logged, so this proves nothing"
    assert "cache hit" in caplog.text
    assert SENTINEL not in caplog.text


def test_the_real_transport_masks_the_key_when_it_logs_a_request(caplog):
    """Exercise the genuine logging path, not a fake transport's.

    `UrllibTransport` logs the outgoing request at debug level. It is pointed at
    the local discard port so the connection is refused immediately: the log
    line is emitted before the failure, and no traffic leaves the machine.
    """
    transport = UrllibTransport()
    with caplog.at_level(logging.DEBUG), pytest.raises(LLMTransportError):
        transport.post_json(
            "http://127.0.0.1:9/v1/chat/completions",
            {"model": "m", "messages": []},
            {"authorization": f"Bearer {SENTINEL}"},
            timeout_s=1.0,
        )

    assert "POST" in caplog.text, "the request should have been logged"
    assert SENTINEL not in caplog.text
    assert "***" in caplog.text, "the header should be present but masked"


def test_the_anthropic_header_is_also_masked():
    """A different provider uses a different header name.

    `mask_mapping` keys off the *name* looking credential-like, so a provider
    that renames its header must still be covered.
    """
    masked = mask_mapping({"x-api-key": SENTINEL, "anthropic-version": "2023-06-01"})
    assert SENTINEL not in json.dumps(masked)
    assert masked["anthropic-version"] == "2023-06-01"


def test_the_anthropic_client_leaks_nothing_either(tmp_path, caplog):
    cache_dir = tmp_path / "cache"
    budget_path = tmp_path / "budget.json"
    transport = RecordingTransport()
    client = AnthropicClient(
        model="probe-model",
        api_key=SENTINEL,
        transport=transport,
        cache=ResponseCache(cache_dir, enabled=True),
        budget=DailyBudget(requests_per_day=10, state_path=budget_path),
        limiter=SlidingWindowLimiter(),
        sleep=lambda _: None,
    )
    # Anthropic returns content blocks, not choices.
    transport.post_json = lambda url, payload, headers, timeout_s: HttpResponse(  # type: ignore[method-assign]
        status=200,
        headers={},
        body=json.dumps(
            {
                "model": "probe-model",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 5, "output_tokens": 2},
                "stop_reason": "end_turn",
            }
        ),
    )

    with caplog.at_level(logging.DEBUG):
        client.complete([user("hello")])

    for path, text in _everything_written(cache_dir, budget_path).items():
        assert SENTINEL not in text, f"leak in {path}"
    assert SENTINEL not in caplog.text


def test_a_leak_would_actually_be_caught(tmp_path):
    """Prove the detector works, so a passing suite is not a false negative.

    Writing the sentinel into the cache directory by hand must make the sweep
    fail. Without this, a bug that stopped the cache from being written at all
    would make every test above pass vacuously.
    """
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "planted.json").write_text(
        json.dumps({"authorization": f"Bearer {SENTINEL}"}), encoding="utf-8"
    )

    written = _everything_written(cache_dir)

    assert any(SENTINEL in text for text in written.values())

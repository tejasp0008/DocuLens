"""A tiny HTTP transport, injectable so tests never touch a network.

Deliberately built on :mod:`urllib.request` rather than an SDK. Both providers
here need exactly one thing -- POST JSON, read JSON back -- and taking
``openai`` or ``httpx`` as a dependency to do that would put a large, churning
package in the core install for a project whose default provider is a mock.
The project rule is that heavy dependencies live in extras; this is how that
rule is kept while still shipping a real client.

The seam is :class:`Transport`. Every test passes a fake one, which is what
makes "429 backoff" and "retry then fail" testable at all: those paths cannot
be exercised against a real provider on demand.
"""

from __future__ import annotations

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from doculens.llm.base import LLMTransportError
from doculens.privacy import mask_mapping

logger = logging.getLogger(__name__)

RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})
"""Statuses worth retrying. Anything else is a caller error and is raised."""

USER_AGENT = "doculens/0.1"
"""Client identifier sent with every request.

Required, not cosmetic: urllib defaults to ``Python-urllib/3.x``, and providers
behind Cloudflare reject that signature with a 403 (error 1010) before the
request ever reaches their API. The value is a generic client name and carries
nothing about the user or the machine.
"""


@dataclass(frozen=True)
class HttpResponse:
    """One HTTP response.

    Attributes:
        status: HTTP status code.
        headers: Response headers, lower-cased keys.
        body: Raw response body.
    """

    status: int
    headers: dict[str, str] = field(default_factory=dict)
    body: str = ""

    def json(self) -> dict[str, Any]:
        """Parse the body as a JSON object.

        Returns:
            The parsed object.

        Raises:
            LLMTransportError: If the body is not a JSON object.
        """
        try:
            parsed = json.loads(self.body or "{}")
        except json.JSONDecodeError as exc:
            raise LLMTransportError(
                f"provider returned status {self.status} with a body that is not JSON: "
                f"{self.body[:200]!r}"
            ) from exc
        if not isinstance(parsed, dict):
            raise LLMTransportError(f"expected a JSON object, got {type(parsed).__name__}")
        return parsed

    @property
    def retry_after_s(self) -> float | None:
        """Return the ``Retry-After`` delay in seconds, if the server sent one.

        Both the numeric-seconds form and the provider-specific
        ``x-ratelimit-reset-*`` headers are read, because Groq sends the latter.

        Returns:
            Seconds to wait, or ``None`` when no usable hint was sent.
        """
        for header in ("retry-after", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens"):
            raw = self.headers.get(header)
            if not raw:
                continue
            seconds = _parse_duration(raw)
            if seconds is not None:
                return seconds
        return None


def _parse_duration(raw: str) -> float | None:
    """Parse a duration that may carry a unit suffix.

    Groq reports resets as ``2.5s`` or ``1m30s`` rather than bare seconds, so a
    plain ``float()`` silently fails and loses the server's own advice about
    how long to wait.

    Args:
        raw: The header value.

    Returns:
        Seconds, or ``None`` if it cannot be parsed.
    """
    text = raw.strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    total = 0.0
    number = ""
    matched = False
    for char in text:
        if char.isdigit() or char == ".":
            number += char
            continue
        if number and char in {"s", "m", "h"}:
            total += float(number) * {"s": 1.0, "m": 60.0, "h": 3600.0}[char]
            matched = True
        number = ""
    return total if matched else None


class Transport(Protocol):
    """Structural type of something that can POST JSON."""

    def post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> HttpResponse:
        """Send a JSON POST and return the response.

        Implementations must return a response for HTTP error statuses rather
        than raising, so the retry layer can decide what is retryable. Only a
        genuine transport failure (DNS, refused connection, timeout) raises.

        Args:
            url: Absolute URL.
            payload: JSON body.
            headers: Request headers.
            timeout_s: Per-request timeout.

        Returns:
            The response.

        Raises:
            LLMTransportError: If the request could not be completed at all.
        """
        ...


@dataclass(frozen=True)
class UrllibTransport:
    """The default transport, built on the standard library."""

    def post_json(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> HttpResponse:
        """Send a JSON POST using :mod:`urllib.request`.

        Args:
            url: Absolute URL.
            payload: JSON body.
            headers: Request headers.
            timeout_s: Per-request timeout.

        Returns:
            The response, including for error statuses.

        Raises:
            LLMTransportError: If the request could not be completed.
        """
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(  # noqa: S310 - https URL from config
            url,
            data=body,
            headers={
                "content-type": "application/json",
                "accept": "application/json",
                "user-agent": USER_AGENT,
                **headers,
            },
            method="POST",
        )
        logger.debug("POST %s headers=%s", url, mask_mapping(headers))
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
                return HttpResponse(
                    status=int(response.status),
                    headers={k.lower(): v for k, v in response.headers.items()},
                    body=response.read().decode("utf-8", errors="replace"),
                )
        except urllib.error.HTTPError as exc:
            # An error status is data for the retry layer, not an exception.
            return HttpResponse(
                status=int(exc.code),
                headers={k.lower(): v for k, v in (exc.headers or {}).items()},
                body=exc.read().decode("utf-8", errors="replace") if exc.fp else "",
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise LLMTransportError(f"could not reach {url}: {exc}") from exc

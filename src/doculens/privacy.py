"""Masking for anything that must not reach a log file.

Two different concerns live here, and they fail differently:

* **Secrets** -- API keys. Leaking one is an incident, so the patterns are
  broad and the replacement keeps no prefix that would help an attacker.
* **PII** -- names, phone numbers, identity references, amounts tied to a
  person. Leaking these is a privacy breach even though the corpus is
  synthetic, and the point of masking them now is that the same code paths will
  one day see real submissions.

Masking is deliberately lossy and one-way. It keeps enough shape to debug with
(``+91 98XXXXXX21``) and not enough to identify anyone. It is applied at the
log boundary, never to the data the pipeline works on.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

MASK = "***"

# Secrets first: these patterns are checked before anything else, because a key
# that also looks like an identifier must still be masked as a key.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    # Both separators: Groq issues `gsk_...` with an underscore while OpenAI
    # and Anthropic use `sk-...`. Matching only the hyphen leaked Groq keys.
    ("api key", re.compile(r"\b(?:sk|gsk|pk|xai|gh[pousr])[-_][A-Za-z0-9_\-]{8,}", re.IGNORECASE)),
    ("bearer token", re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{8,}", re.IGNORECASE)),
    ("anthropic key", re.compile(r"\bsk-ant-[A-Za-z0-9._\-]{8,}", re.IGNORECASE)),
)

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?:\+91[\s-]?)?\b[6-9]\d{9}\b")
_PAN_LIKE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_GSTIN_LIKE = re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z][A-Z0-9]\b")
_POLICY_LIKE = re.compile(r"\bPOL-[A-Z]{2}-\d{4}-\d{4,}\b")
_CLAIM_LIKE = re.compile(r"\bCLM/\d{4}/\d{4,}\b")
_LONG_DIGITS = re.compile(r"\b\d{8,}\b")

_SENSITIVE_KEYS = (
    "api_key",
    "apikey",
    "authorization",
    "token",
    "secret",
    "password",
    "key",
)


def mask_secrets(text: str) -> str:
    """Remove anything that looks like a credential.

    Args:
        text: Text about to be logged.

    Returns:
        The text with credentials replaced. No prefix of the secret is kept.
    """
    masked = text
    for _, pattern in _SECRET_PATTERNS:
        masked = pattern.sub(MASK, masked)
    return masked


def _keep_edges(value: str, lead: int, tail: int) -> str:
    """Return a value with its middle replaced by ``X``.

    Args:
        value: The value to mask.
        lead: Characters to keep at the start.
        tail: Characters to keep at the end.

    Returns:
        The masked value, or a full mask when it is too short to mask safely.
    """
    if len(value) <= lead + tail:
        return MASK
    return f"{value[:lead]}{'X' * (len(value) - lead - tail)}{value[-tail:]}"


def mask_pii(text: str) -> str:
    """Mask personal data and identity references in text.

    Secrets are masked first, so a credential that also matches an identifier
    pattern is still removed.

    Args:
        text: Text about to be logged.

    Returns:
        The masked text.
    """
    masked = mask_secrets(text)
    masked = _EMAIL.sub(MASK, masked)
    masked = _PHONE.sub(lambda m: _keep_edges(m.group(0), 4, 2), masked)
    masked = _GSTIN_LIKE.sub(lambda m: _keep_edges(m.group(0), 2, 2), masked)
    masked = _PAN_LIKE.sub(lambda m: _keep_edges(m.group(0), 2, 1), masked)
    masked = _POLICY_LIKE.sub(lambda m: _keep_edges(m.group(0), 8, 2), masked)
    masked = _CLAIM_LIKE.sub(lambda m: _keep_edges(m.group(0), 8, 2), masked)
    return _LONG_DIGITS.sub(lambda m: _keep_edges(m.group(0), 2, 2), masked)


def mask_mapping(values: Mapping[str, Any]) -> dict[str, Any]:
    """Mask a mapping before logging it.

    Keys whose name suggests a credential are masked whole, regardless of what
    the value looks like, because an unrecognised key format is still a key.

    Args:
        values: The mapping to mask, for example request headers.

    Returns:
        A new mapping safe to log.
    """
    masked: dict[str, Any] = {}
    for key, value in values.items():
        if any(marker in key.lower() for marker in _SENSITIVE_KEYS):
            masked[key] = MASK
        elif isinstance(value, str):
            masked[key] = mask_pii(value)
        elif isinstance(value, Mapping):
            masked[key] = mask_mapping(value)
        else:
            masked[key] = value
    return masked


def preview(text: str, limit: int = 160) -> str:
    """Return a short masked excerpt of text, for debug logging.

    Args:
        text: Text to preview.
        limit: Maximum characters to keep.

    Returns:
        A masked, truncated, single-line excerpt.
    """
    collapsed = " ".join(mask_pii(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return f"{collapsed[:limit]}... ({len(collapsed)} chars)"

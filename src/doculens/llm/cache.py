"""An on-disk response cache keyed by the exact inputs of a call.

Enabled by default, for two reasons that matter more than speed. A free tier is
a fixed number of requests per day, and re-running an evaluation because a
later stage crashed should not spend it twice. And an experiment that is
re-run must produce the same numbers: a cached response makes a pipeline over a
non-deterministic model reproducible for as long as the cache lives.

The key covers everything that can change an answer -- provider, model,
messages, requested schema, temperature and the other sampling options -- so a
changed prompt is a different entry rather than a stale hit. Entries are plain
JSON files, deliberately readable: a cached answer is evidence about a run, and
evidence you cannot read is not much use.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CACHE_VERSION = 1
"""Bumped when the stored shape changes, which invalidates old entries."""

_SHARD_WIDTH = 2


def cache_key(
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    schema_name: str | None,
    options: dict[str, Any],
) -> str:
    """Return the cache key for one call.

    Args:
        provider: Provider name.
        model: Model identifier.
        messages: The conversation, as plain dictionaries.
        schema_name: Name of the requested schema, or ``None``.
        options: Sampling options that affect the answer.

    Returns:
        A hex digest.
    """
    payload = {
        "version": CACHE_VERSION,
        "provider": provider,
        "model": model,
        "messages": messages,
        "schema": schema_name,
        "options": {k: options[k] for k in sorted(options)},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ResponseCache:
    """A content-addressed cache of completions.

    Attributes:
        directory: Where entries are written.
        enabled: Whether reads and writes happen at all.
    """

    directory: Path
    enabled: bool = True

    def _path(self, key: str) -> Path:
        """Return the file path for a key.

        Args:
            key: Cache key.

        Returns:
            The path, sharded by the first bytes of the key so that a few
            thousand entries do not land in one directory.
        """
        return self.directory / key[:_SHARD_WIDTH] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        """Return a cached payload.

        Args:
            key: Cache key.

        Returns:
            The stored payload, or ``None`` on a miss. A corrupt entry is
            treated as a miss and removed rather than raising: a half-written
            file from an interrupted run must not break the next one.
        """
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("discarding unreadable cache entry %s: %s", path.name, exc)
            path.unlink(missing_ok=True)
            return None
        if not isinstance(payload, dict) or payload.get("version") != CACHE_VERSION:
            return None
        return payload

    def put(self, key: str, payload: dict[str, Any]) -> None:
        """Store a payload.

        Written to a temporary file and moved into place, so a crash mid-write
        cannot leave a truncated entry that a later run would read.

        Args:
            key: Cache key.
            payload: The payload to store.
        """
        if not self.enabled:
            return
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps({**payload, "version": CACHE_VERSION}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            temporary.replace(path)
        except OSError as exc:  # pragma: no cover - disk failure
            logger.warning("could not write cache entry %s: %s", path.name, exc)

    def size(self) -> int:
        """Return the number of stored entries.

        Returns:
            How many cache files exist.
        """
        if not self.directory.is_dir():
            return 0
        return sum(1 for _ in self.directory.rglob("*.json"))

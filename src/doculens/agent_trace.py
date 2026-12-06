"""A JSONL trace of one bundle's workflow, with every string PII-masked.

Hard limits live here too, because a limit that is only checked in prose is not
a limit: :meth:`Trace.step` raises once a bound is crossed and the workflow
turns that into an ESCALATE.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from doculens.privacy import mask_pii

logger = logging.getLogger(__name__)


class LimitExceededError(RuntimeError):
    """A hard limit (tool calls or wall-clock) was crossed."""


def mask_value(value: Any) -> Any:
    """Mask every string inside a JSON-like value.

    Args:
        value: Any nesting of dict, list, tuple and scalars.

    Returns:
        A copy with each string passed through :func:`mask_pii`.
    """
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, dict):
        return {str(k): mask_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [mask_value(v) for v in value]
    return value


class Trace:
    """Ordered, masked, bounded record of what the workflow did."""

    def __init__(
        self, bundle_id: str, path: Path | None, max_calls: int, max_seconds: float
    ) -> None:
        """Start a trace.

        Args:
            bundle_id: Bundle being decided.
            path: JSONL to append to, or ``None`` to keep events in memory only.
            max_calls: Hard limit on tool calls.
            max_seconds: Hard wall-clock limit.
        """
        self.bundle_id = bundle_id
        self.path = path
        self.max_calls = max_calls
        self.max_seconds = max_seconds
        self.started = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.tools: list[str] = []

    def step(self, node: str, tool: str | None = None, **detail: Any) -> None:
        """Record one event, enforcing the limits first.

        Args:
            node: Workflow node, e.g. ``read`` or ``decide``.
            tool: Tool called, if any; counted against the call limit.
            **detail: Small facts about the step. Strings are masked.

        Raises:
            LimitExceededError: If a hard limit would be crossed.
        """
        if tool is not None and len(self.tools) >= self.max_calls:
            raise LimitExceededError(f"tool-call limit {self.max_calls} reached")
        if time.monotonic() - self.started > self.max_seconds:
            raise LimitExceededError(f"wall-clock limit {self.max_seconds:.0f}s reached")
        if tool is not None:
            self.tools.append(tool)
        event = mask_value(
            {"seq": len(self.events), "bundle_id": self.bundle_id, "node": node, "tool": tool}
            | detail
        )
        self.events.append(event)
        logger.debug("trace %s", json.dumps(event, ensure_ascii=False))

    def flush(self) -> None:
        """Append the events to the JSONL file, if there is one."""
        if self.path is None or not self.events:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            for event in self.events:
                handle.write(json.dumps(event, ensure_ascii=False) + "\n")

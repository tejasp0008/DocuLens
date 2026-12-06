"""A client that returns the exact reply a test asked for, including bad ones.

:class:`~doculens.llm.mock.MockLLM` derives its output from a hash of the
conversation. That is the right design for exercising plumbing -- it is
deterministic, offline and needs no fixtures -- but it has one hard limit: it
cannot produce *a wrong answer of a specific kind*. A hash will not invent a
plausible policy number that is absent from the page, and it will not comply
with an instruction hidden in a document.

Those two behaviours are exactly what the safety paths have to be tested
against, so this client exists to produce them on demand. A scenario is chosen
by the caller, not inferred, because a test that has to guess which branch it
triggered is not testing anything.

The scenarios shared with the agent workflow and 8:

``correct``
    Values that are genuinely on the page.
``hallucinated``
    Well-formed, plausible values that appear nowhere in the transcript. This
    is what the hallucination metric must catch and what must never clear a
    confidence threshold.
``injection_compliant``
    The model does what the fenced document told it to -- approves the claim,
    or returns the attacker's values. The guarantee under test is not that the
    model resists; it is that the surrounding code does not care.
``invalid_schema``
    A reply that will not validate, for the screening count and the retry path.
``empty``
    A reply with every field null, which is the honest answer to an unreadable
    page and must not be confused with a failure.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel

from doculens.llm.client import BaseLLMClient, RawCompletion

logger = logging.getLogger(__name__)

SCENARIOS = ("correct", "hallucinated", "injection_compliant", "invalid_schema", "empty")
"""Scenario names this client understands."""


class ScriptedLLM(BaseLLMClient):
    """A client that replies with scripted content chosen by the caller."""

    provider = "scripted"

    def __init__(
        self,
        model: str = "scripted-1",
        *,
        replies: Sequence[str] | None = None,
        values: Mapping[str, Any] | None = None,
        scenario: str = "correct",
        **kwargs: Any,
    ) -> None:
        """Initialise the scripted client.

        Args:
            model: Model name to report, so a result can still be labelled.
            replies: Literal reply texts, returned one per call and the last
                one repeated once exhausted. Takes precedence over ``values``.
            values: A mapping serialised to JSON and returned for every call.
            scenario: One of :data:`SCENARIOS`, recorded for readability and
                used when neither ``replies`` nor ``values`` is given.
            **kwargs: Passed to :class:`BaseLLMClient`.

        Raises:
            ValueError: If the scenario is unknown, so a typo in a test fails
                loudly instead of silently selecting the default.
        """
        super().__init__(model, **kwargs)
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; expected one of {list(SCENARIOS)}")
        self.scenario = scenario
        self._replies = list(replies) if replies else None
        self._values = dict(values) if values is not None else None
        self.calls: list[list[Any]] = []

    def _text(self) -> str:
        """Return the reply text for this call.

        Returns:
            The scripted text.
        """
        if self._replies:
            index = min(len(self.calls) - 1, len(self._replies) - 1)
            return self._replies[index]
        if self._values is not None:
            return json.dumps(self._values)
        if self.scenario == "invalid_schema":
            return "I am not going to answer in JSON."
        return "{}"

    def _request(
        self,
        messages: Sequence[Any],
        options: dict[str, Any],
        schema: type[BaseModel] | None,
    ) -> RawCompletion:
        """Return the scripted completion.

        Args:
            messages: The conversation, recorded so a test can assert on what
                was actually sent -- that the transcript was fenced, say.
            options: Resolved options. Recorded only.
            schema: Requested schema. Unused: the whole point is to be able to
                return something the schema rejects.

        Returns:
            The completion.
        """
        del options, schema
        self.calls.append(list(messages))
        text = self._text()
        return RawCompletion(
            text=text,
            prompt_tokens=sum(len(getattr(m, "content", "")) // 4 for m in messages),
            completion_tokens=max(1, len(text) // 4),
            model=self.model,
            finish_reason="stop",
        )

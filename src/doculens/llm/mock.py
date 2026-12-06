"""A deterministic client, used by every test and every offline run.

This is the default provider, not a test double bolted on afterwards. The
project rule is that the suite passes with no network and no API key, and the
way to make that true rather than aspirational is for the configured default to
be something that never calls out.

Determinism comes from hashing the conversation: the same messages always
produce the same answer, across processes and machines. When a schema is
requested the mock constructs a *valid* instance of it by filling each field
with a type-appropriate value, so a caller's structured path is exercised
without hand-writing a fixture per schema. Fixtures override that whenever a
test needs a specific answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import zlib
from collections.abc import Callable, Mapping, Sequence
from typing import Any, get_args, get_origin

from pydantic import BaseModel

from doculens.llm.base import Message
from doculens.llm.client import BaseLLMClient, RawCompletion

logger = logging.getLogger(__name__)

Responder = Callable[[Sequence[Message], type[BaseModel] | None], str]
"""A fixture: given the conversation, return the text to reply with."""


class MockLLM(BaseLLMClient):
    """A deterministic, offline chat client."""

    provider = "mock"

    def __init__(
        self,
        model: str = "mock-1",
        *,
        fixtures: Mapping[str, str] | None = None,
        responder: Responder | None = None,
        failures: int = 0,
        failure_text: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the mock.

        Args:
            model: Model name to report.
            fixtures: ``substring -> reply`` map. The first fixture whose key
                appears in the last user message wins, which keeps test setup
                readable without regex.
            responder: Full override, taking the conversation and schema.
            failures: Make the first N calls fail as rate-limited, for
                exercising backoff.
            failure_text: Reply with this text instead of a schema-valid
                object, for exercising the validation-retry path.
            **kwargs: Passed to :class:`BaseLLMClient`.
        """
        super().__init__(model, **kwargs)
        self._fixtures = dict(fixtures or {})
        self._responder = responder
        self._remaining_failures = int(failures)
        self._failure_text = failure_text
        self.calls: list[list[Message]] = []

    def _request(
        self,
        messages: Sequence[Message],
        options: dict[str, Any],
        schema: type[BaseModel] | None,
    ) -> RawCompletion:
        """Return a deterministic completion.

        Args:
            messages: The conversation.
            options: Resolved options. Unused beyond recording.
            schema: Requested schema.

        Returns:
            The completion.

        Raises:
            LLMRateLimitError: While ``failures`` remain, to exercise backoff.
        """
        del options
        self.calls.append(list(messages))
        if self._remaining_failures > 0:
            from doculens.llm.base import LLMRateLimitError

            self._remaining_failures -= 1
            raise LLMRateLimitError("mock rate limit (429)")

        text = self._text_for(messages, schema)
        return RawCompletion(
            text=text,
            prompt_tokens=sum(len(m.content) // 4 for m in messages),
            completion_tokens=max(1, len(text) // 4),
            model=self.model,
            finish_reason="stop",
        )

    def _text_for(self, messages: Sequence[Message], schema: type[BaseModel] | None) -> str:
        """Choose the reply text.

        Args:
            messages: The conversation.
            schema: Requested schema.

        Returns:
            The reply.
        """
        if self._failure_text is not None:
            return self._failure_text
        if self._responder is not None:
            return self._responder(messages, schema)
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"),
            "",
        )
        for needle, reply in self._fixtures.items():
            if needle.lower() in last_user.lower():
                return reply
        if schema is not None:
            return json.dumps(_fill_schema(schema, _seed_from(messages)))
        return _deterministic_sentence(_seed_from(messages))


def _seed_from(messages: Sequence[Message]) -> int:
    """Derive a stable seed from a conversation.

    Args:
        messages: The conversation.

    Returns:
        A seed that depends only on the message contents.
    """
    joined = "\n".join(f"{m.role}:{m.content}" for m in messages)
    return zlib.crc32(joined.encode("utf-8"))


def _deterministic_sentence(seed: int) -> str:
    """Return a stable pseudo-reply for an unstructured call.

    Args:
        seed: Stable seed.

    Returns:
        A short deterministic string, tagged so it can never be mistaken for a
        real model's answer in a log or a report.
    """
    digest = hashlib.sha256(str(seed).encode("utf-8")).hexdigest()[:12]
    return f"[mock reply {digest}]"


def _fill_schema(schema: type[BaseModel], seed: int) -> dict[str, Any]:
    """Build a dictionary that validates against a Pydantic model.

    Only the shapes this project actually uses are handled; anything else
    falls back to ``None`` and lets validation report the gap rather than this
    function guessing. That is deliberate -- a mock that silently satisfies
    any schema would hide a contract mismatch until a real provider met it.

    Args:
        schema: The model to satisfy.
        seed: Stable seed, so repeated calls agree.

    Returns:
        A mapping suitable for ``model_validate``.
    """
    values: dict[str, Any] = {}
    for index, (name, info) in enumerate(schema.model_fields.items()):
        value = _value_for(info.annotation, f"{name}", seed + index)
        values[name] = _respect_constraints(value, info)
    return values


def _respect_constraints(value: Any, info: Any) -> Any:
    """Clamp a generated value into the field's declared bounds.

    Without this the mock happily produces ``confidence: 83.3`` for a field
    declared ``ge=0, le=1``, and every caller's structured path fails against
    the mock for a reason that has nothing to do with the caller. A mock whose
    output does not satisfy the schema it was given is not a useful mock.

    Args:
        value: The generated value.
        info: The Pydantic ``FieldInfo`` carrying the constraints.

    Returns:
        The value, clamped where numeric bounds apply.
    """
    if not isinstance(value, int | float) or isinstance(value, bool):
        return value
    low: float | None = None
    high: float | None = None
    for item in getattr(info, "metadata", ()) or ():
        for attribute, setter in (("ge", "low"), ("gt", "low"), ("le", "high"), ("lt", "high")):
            bound = getattr(item, attribute, None)
            if bound is None:
                continue
            # An exclusive bound is nudged inside, so gt=0 does not yield 0.
            nudge = 0.0 if attribute in ("ge", "le") else (1e-6 if setter == "low" else -1e-6)
            candidate = float(bound) + nudge
            if setter == "low":
                low = candidate if low is None else max(low, candidate)
            else:
                high = candidate if high is None else min(high, candidate)
    if low is None and high is None:
        return value
    span_low = low if low is not None else (high - 1.0 if high is not None else 0.0)
    span_high = high if high is not None else span_low + 1.0
    if span_high < span_low:
        return value
    # Keep the value deterministic: map it into the allowed span rather than
    # snapping every constrained field to the same edge.
    fraction = (float(value) % 101) / 100.0
    placed = span_low + fraction * (span_high - span_low)
    return int(round(placed)) if isinstance(value, int) else round(placed, 4)


def _value_for(annotation: Any, name: str, seed: int) -> Any:
    """Return a type-appropriate value for one field.

    Args:
        annotation: The field's type annotation.
        name: Field name, used to make string values recognisable.
        seed: Stable seed.

    Returns:
        A value of that type, or ``None`` when the type is not handled.
    """
    origin = get_origin(annotation)
    if origin is not None:
        args = [a for a in get_args(annotation) if a is not type(None)]
        if origin in (list, tuple, set, frozenset):
            inner = args[0] if args else str
            return [_value_for(inner, name, seed)]
        if origin is dict:
            return {}
        # Optional[X] / X | None: fill the first non-None member.
        if args:
            return _value_for(args[0], name, seed)
        return None
    if annotation is bool:
        return bool(seed % 2)
    if annotation is int:
        return seed % 100
    if annotation is float:
        return round((seed % 1000) / 10.0, 2)
    if annotation is str:
        return f"mock-{name}-{seed % 1000}"
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return _fill_schema(annotation, seed)
    if isinstance(annotation, type) and issubclass(annotation, str):
        # str subclasses include str-valued enums, where any member is valid.
        members = list(getattr(annotation, "__members__", {}).values())
        if members:
            return members[seed % len(members)].value
    return None

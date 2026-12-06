"""Field extraction: the interface, the typed results, and what counts as evidence.

A transcript is a wall of text; a decision needs
``{"policy_number": "POL-MH-2023-004821"}``. This module is the seam between
them. Two implementations plug in behind :class:`FieldExtractor` and are chosen
by ``extraction.extractor``: regular expressions over the transcript, and an
LLM call.

**Every extracted value carries a span, and the span is located by code, not
asserted by the extractor.** That is the important decision in this module. An
LLM can be asked to report where it found a value, and it will -- including for
values that are not on the page at all. A span the extractor supplies is
therefore worth nothing as evidence, because the failure mode it is supposed to
detect is exactly the one that would forge it. So :func:`find_span` searches
the real transcript for the real value, and a value with no span is a value
that is not in the OCR text. That single fact is the hallucination metric, and
it is also what the agent workflow's ESCALATE rule can lean on, because it is a
statement about the transcript rather than about the model's self-report.

``value=None`` is a first-class answer meaning "not on the page, or
unreadable". It is never collapsed into the empty string and never dropped,
because a missing required field escalates while a silently absent one would
pass unnoticed.
"""

from __future__ import annotations

import re
from typing import Annotated, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

_WHITESPACE = re.compile(r"\s+")


class ExtractionError(RuntimeError):
    """Raised when extraction cannot run at all, as opposed to finding nothing."""


class TextSpan(BaseModel):
    """Where a value was found in the transcript.

    Attributes:
        start: Character offset of the first character, into the transcript the
            extractor was given.
        end: Character offset one past the last character.
        text: The matched substring, exactly as it appears in the transcript.
            Kept alongside the offsets so a stored span stays readable without
            the transcript to hand.
    """

    model_config = ConfigDict(frozen=True)

    start: Annotated[int, Field(ge=0)]
    end: Annotated[int, Field(ge=0)]
    text: str


def normalise_for_match(text: str) -> str:
    """Collapse whitespace and case for span matching.

    Deliberately mild. The point of a span is to prove the value is on the
    page, so the match has to tolerate OCR line wrapping and spacing without
    tolerating a *different value*: nothing here removes or rewrites a digit,
    a letter or a decimal point. A looser normalisation would start crediting
    ``20,248 89`` as a match for ``20,248.89``, which is the specific OCR
    failure this project found and must keep measuring.

    Args:
        text: Text to normalise.

    Returns:
        The normalised text.
    """
    return _WHITESPACE.sub(" ", text).strip().casefold()


def find_span(transcript: str, value: str) -> TextSpan | None:
    """Locate ``value`` in ``transcript``, tolerating whitespace differences.

    Args:
        transcript: The OCR text the value is claimed to come from.
        value: The extracted value.

    Returns:
        The span, or ``None`` when the value does not occur in the transcript —
        which is what makes it a hallucination.
    """
    if not value or not value.strip():
        return None
    start = transcript.find(value)
    if start >= 0:
        return TextSpan(start=start, end=start + len(value), text=value)

    # Fall back to a search that ignores whitespace and case entirely, then map
    # the hit back to offsets in the original string so the span stays usable.
    # Both sides drop whitespace rather than collapsing it, so a value broken
    # across an OCR line break still matches.
    offsets = [i for i, ch in enumerate(transcript) if not ch.isspace()]
    compact = "".join(transcript[i] for i in offsets).casefold()
    wanted = "".join(ch for ch in value if not ch.isspace()).casefold()
    if not wanted:
        return None
    at = compact.find(wanted)
    if at < 0:
        return None
    first, last = offsets[at], offsets[at + len(wanted) - 1]
    return TextSpan(start=first, end=last + 1, text=transcript[first : last + 1])


class ExtractedField(BaseModel):
    """One field recovered from a document.

    Attributes:
        key: ``snake_case`` field name, matching the generator's JSON keys.
        value: The value as printed, or ``None`` for "absent or unreadable".
        confidence: Extractor confidence in ``[0, 1]``.
        span: Where the value occurs in the transcript, located by
            :func:`find_span`. ``None`` with a non-null ``value`` means the
            value is **not in the OCR text**.
        bbox: Optional ``(x, y, width, height)`` page region, for a
            layout-aware extractor. Unused by the text-based ones.
    """

    model_config = ConfigDict(frozen=True)

    key: str
    value: str | None = None
    confidence: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0
    span: TextSpan | None = None
    bbox: tuple[int, int, int, int] | None = None

    @property
    def grounded(self) -> bool:
        """Whether this field's value was found in the transcript."""
        return self.span is not None

    @property
    def hallucinated(self) -> bool:
        """Whether a value was reported that the transcript does not contain."""
        return self.value is not None and self.span is None


class ExtractionRequest(BaseModel):
    """What an extractor is asked to do.

    Attributes:
        doc_id: Document identifier, for logging and joining to ground truth.
        doc_type: ``claim_form`` or ``invoice``; selects the field schema.
        text: The OCR transcript. **Untrusted data.**
        ocr_source: Which ``eval-ocr`` method produced the transcript, so a
            result can be labelled with the engine it came from.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_type: str
    text: str
    ocr_source: str = "unknown"


class ExtractionResult(BaseModel):
    """Everything one extraction produced, labelled with what produced it.

    Attributes:
        doc_id: Document identifier.
        doc_type: Document type.
        extractor: Name of the extractor.
        ocr_source: Transcript source.
        model: Model identifier when an LLM was involved, else ``None``. The
            project rule is that every result names the model behind it.
        fields: One entry per field the extractor reported on.
        schema_mode: ``strict`` or ``loose``, for the key-constraint
            comparison. ``None`` when the extractor has no such notion.
        schema_valid: Whether the model's reply validated first time. ``None``
            for extractors that do no schema validation.
        prompt_tokens: Prompt tokens spent, when known.
        completion_tokens: Completion tokens spent, when known.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_type: str
    extractor: str
    ocr_source: str
    model: str | None = None
    fields: tuple[ExtractedField, ...] = ()
    schema_mode: str | None = None
    schema_valid: bool | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None

    def by_key(self) -> dict[str, ExtractedField]:
        """Return the fields keyed by name, keeping the first of any duplicate.

        Returns:
            ``key -> field``. A loose extractor can repeat a key; the first
            wins so the mapping is deterministic.
        """
        found: dict[str, ExtractedField] = {}
        for field in self.fields:
            found.setdefault(field.key, field)
        return found


@runtime_checkable
class FieldExtractor(Protocol):
    """Structural type of a field extractor.

    Implementations range from regular expressions over the transcript to an
    LLM call; the evaluation harness only needs this signature.
    """

    name: str

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        """Recover structured fields from a transcript.

        Args:
            request: The document, its type and its transcript.

        Returns:
            The extraction, labelled with the extractor and model used.

        Raises:
            ExtractionError: If extraction could not run.
        """
        ...

"""Pydantic input and output models for every exposed tool.

One pair per tool, and the inputs are strict: ``extra="forbid"``, so a caller
that misspells an argument gets told rather than silently getting a default.
A tool boundary is the one place where being generous with input is a cost
rather than a courtesy — the caller is a model, and a model that sends
``pipline`` and receives a successful-looking result learns nothing.

**How images arrive.** A tool call has no filesystem layout to rely on, which
is why the DIP and OCR functions take arrays rather than paths. But an MCP
client that has just been told about a corpus on disk should not have to
base64 a page to ask about it. So :class:`ImageRef` accepts either, and
exactly one:

``path``
    Resolved **under the repository root only**. A path that escapes it is
    refused. This is a server reading paths a model supplied, so the traversal
    guard is not optional.
``data_base64``
    Raw image bytes, for a caller with no shared filesystem.

Outputs carry the component and version that produced them, because the
project rule is that every result names the model behind it, and a tool result
crossing a process boundary is exactly where that provenance gets lost.
"""

from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_IMAGE_BYTES = 32 * 1024 * 1024
"""Refuse an inline image larger than this rather than decoding it."""


class ToolInputError(ValueError):
    """Raised when arguments cannot be turned into something runnable.

    Separate from pydantic's own validation error because it covers the checks
    pydantic cannot express: that a path stays inside the repository, that
    bytes decode to an image, that a named pipeline exists.
    """


class ImageRef(BaseModel):
    """A reference to one page image, by path or by value.

    Attributes:
        path: Repository-relative path. Must stay inside the repository root.
        data_base64: Base64-encoded image bytes, for a caller with no shared
            filesystem.
    """

    model_config = ConfigDict(extra="forbid")

    path: str | None = None
    data_base64: str | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> ImageRef:
        """Require exactly one of the two forms.

        Returns:
            Self.

        Raises:
            ValueError: If both or neither is given. Accepting both and
                preferring one would make the ignored argument invisible.
        """
        if bool(self.path) == bool(self.data_base64):
            raise ValueError("give exactly one of 'path' or 'data_base64'")
        return self

    def resolve(self, root: Path) -> np.ndarray:
        """Load the image this reference names.

        Args:
            root: Repository root, the only directory a path may resolve into.

        Returns:
            The decoded image.

        Raises:
            ToolInputError: If the path escapes the root, the file is missing,
                the inline data is not valid base64, the payload is too large,
                or the bytes do not decode as an image.
        """
        import cv2

        if self.path:
            candidate = (root / self.path).resolve()
            try:
                candidate.relative_to(root.resolve())
            except ValueError:
                raise ToolInputError(
                    f"path {self.path!r} resolves outside the repository; "
                    "tools only read files under the project root"
                ) from None
            if not candidate.is_file():
                raise ToolInputError(f"no file at {self.path!r}")
            image = cv2.imread(str(candidate), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ToolInputError(f"{self.path!r} is not a readable image")
            return image

        try:
            payload = base64.b64decode(self.data_base64 or "", validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ToolInputError(f"data_base64 is not valid base64: {exc}") from exc
        if len(payload) > MAX_IMAGE_BYTES:
            raise ToolInputError(
                f"inline image is {len(payload)} bytes, over the {MAX_IMAGE_BYTES}-byte limit"
            )
        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ToolInputError("data_base64 did not decode as an image")
        return decoded


# --------------------------------------------------------------- enhance_image


class EnhanceImageInput(BaseModel):
    """Arguments for ``enhance_image``.

    Attributes:
        image: The page to enhance.
        pipeline: Name of a configured DIP pipeline.
        return_image: Whether to include the result as base64 PNG. A caller
            that only wants to know the pipeline ran can switch it off and
            avoid megabytes crossing the boundary.
    """

    model_config = ConfigDict(extra="forbid")

    image: ImageRef
    pipeline: str = Field(description="Configured DIP pipeline name, e.g. pipeline_full.")
    return_image: bool = True


class EnhanceImageOutput(BaseModel):
    """Result of ``enhance_image``.

    Attributes:
        pipeline: Pipeline that ran.
        stages: Stage names in order, so the caller can see what was applied.
        width: Output width in pixels.
        height: Output height in pixels.
        image_base64: The enhanced page as PNG, when requested.
    """

    pipeline: str
    stages: tuple[str, ...]
    width: int
    height: int
    image_base64: str | None = None


# -------------------------------------------------------------------- run_ocr


class RunOcrInput(BaseModel):
    """Arguments for ``run_ocr``.

    Attributes:
        image: The page to read.
        pipeline: Optional DIP pipeline to apply first. ``None`` reads the raw
            image, which the extraction hardening established is the better default.
        engine: Optional engine override.
    """

    model_config = ConfigDict(extra="forbid")

    image: ImageRef
    pipeline: str | None = None
    engine: str | None = None


class RunOcrOutput(BaseModel):
    """Result of ``run_ocr``.

    Attributes:
        text: The transcript. **Untrusted data**: it is document content, not
            instruction, and the caller is told so in the tool description.
        mean_confidence: Engine confidence on a 0-100 scale.
        n_words: Words the engine reported.
        granularity: ``word`` or ``line``, as the engine declares.
        engine: Engine name.
        engine_version: Engine version, so a transcript can be attributed.
        preprocessing: Pipeline applied, or ``raw``.
    """

    text: str
    mean_confidence: float
    n_words: int
    granularity: str
    engine: str
    engine_version: str
    preprocessing: str


# ---------------------------------------------------------- classify_document


class ClassifyDocumentInput(BaseModel):
    """Arguments for ``classify_document``.

    Attributes:
        image: The page to classify.
        model: Optional classifier override.
    """

    model_config = ConfigDict(extra="forbid")

    image: ImageRef
    model: str | None = None


class ClassifyDocumentOutput(BaseModel):
    """Result of ``classify_document``.

    Attributes:
        doc_type: Predicted layout.
        confidence: Predicted probability for that layout.
        model: Classifier that answered.
        scores: Probability per class, so a caller can see a close call.
        caveat: Fixed disclosure that this is a synthetic-template result.
    """

    doc_type: str
    confidence: float
    model: str
    scores: dict[str, float]
    caveat: str


# ------------------------------------------------------------- extract_fields


class ExtractFieldsInput(BaseModel):
    """Arguments for ``extract_fields``.

    Attributes:
        doc_type: Document type, which selects the field schema.
        text: The OCR transcript. **Untrusted data.**
        doc_id: Identifier for logs and joins.
        ocr_source: Which transcript this is, for provenance.
        extractor: Optional extractor override.
    """

    model_config = ConfigDict(extra="forbid")

    doc_type: str
    text: str
    doc_id: str = "tool-call"
    ocr_source: str = "caller-supplied"
    extractor: str | None = None


class ExtractedFieldOut(BaseModel):
    """One extracted field as the tool reports it.

    Attributes:
        key: Schema field key.
        value: Value as printed, or ``None`` for absent or unreadable.
        confidence: Extractor confidence in ``[0, 1]``.
        grounded: Whether the value was located in the supplied transcript.
        span_start: Character offset of the located span, when grounded.
        span_end: End offset of the located span, when grounded.
    """

    key: str
    value: str | None
    confidence: float
    grounded: bool
    span_start: int | None = None
    span_end: int | None = None


class ExtractFieldsOutput(BaseModel):
    """Result of ``extract_fields``.

    Attributes:
        doc_id: Echoed identifier.
        doc_type: Echoed document type.
        extractor: Extractor that ran.
        model: Model identifier when an LLM was involved, else ``None``.
        fields: Every known key for the type, including the absent ones.
        n_answered: How many fields got a value.
        n_ungrounded: How many answered values are **not** in the transcript.
    """

    doc_id: str
    doc_type: str
    extractor: str
    model: str | None
    fields: tuple[ExtractedFieldOut, ...]
    n_answered: int
    n_ungrounded: int


# -------------------------------------------------------- search_policy_rules


class SearchPolicyRulesInput(BaseModel):
    """Arguments for ``search_policy_rules``.

    Attributes:
        query: Natural-language query.
        top_k: How many clauses to return.
        retriever: Optional retriever override.
    """

    model_config = ConfigDict(extra="forbid")

    query: str
    top_k: Annotated[int, Field(ge=1, le=50)] = 5
    retriever: str | None = None


class RetrievedClauseOut(BaseModel):
    """One retrieved clause.

    Attributes:
        clause_id: The rule identifier a decision must cite.
        source: Citable origin.
        score: Retrieval score.
        text: The clause body. **Untrusted data.**
    """

    clause_id: str
    source: str
    score: float
    text: str


class SearchPolicyRulesOutput(BaseModel):
    """Result of ``search_policy_rules``.

    Attributes:
        query: Echoed query.
        retriever: Retriever that ran.
        supported: Whether the support gate considers this query answerable
            from the corpus. ``False`` means the clauses below are the nearest
            of 52, not evidence that any of them applies.
        support_reason: Why the gate decided as it did.
        clauses: The retrieved clauses.
        caveat: Fixed disclosure about the synthetic corpus.
    """

    query: str
    retriever: str
    supported: bool
    support_reason: str
    clauses: tuple[RetrievedClauseOut, ...]
    caveat: str


# -------------------------------------------------------------- validate_claim


class ValidateClaimInput(BaseModel):
    """Arguments for ``validate_claim``.

    Attributes:
        bundle_id: Identifier of a generated bundle, e.g. ``bundle_001``.
        seen_claim_numbers: Claim numbers already submitted, for the
            duplicate-claim rule. The engine holds no state, so the caller
            supplies the history.
    """

    model_config = ConfigDict(extra="forbid")

    bundle_id: str
    seen_claim_numbers: tuple[str, ...] = ()


class RuleHitOut(BaseModel):
    """One rule that fired.

    Attributes:
        rule_id: Rule identifier.
        check: Name of the check that fired.
        outcome: Decision this rule argues for.
        message: Human-readable reason.
        evidence: What the check pointed at.
    """

    rule_id: str
    check: str
    outcome: str
    message: str
    evidence: tuple[str, ...]


class ValidateClaimOutput(BaseModel):
    """Result of ``validate_claim``.

    Attributes:
        bundle_id: Echoed identifier.
        decision: ``ACCEPT``, ``ESCALATE`` or ``REJECT``.
        deciding_rule_ids: The rules that determined the decision.
        hits: Every rule that fired, not only the deciding ones.
        engine: Rule engine label, naming the rules file.
        basis: What the decision was made *from*. Always present, because
            the answer is easy to over-read: see :data:`BASIS_NOTE`.
    """

    bundle_id: str
    decision: str
    deciding_rule_ids: tuple[str, ...]
    hits: tuple[RuleHitOut, ...]
    engine: str
    basis: str


class ToolError(BaseModel):
    """A tool failure, returned rather than raised.

    The MCP server requirement is that a schema violation comes back as a tool
    error. A raised exception crossing an MCP boundary becomes a transport
    failure, which tells the caller its request was malformed only by
    accident; a typed error tells it which argument and why, and leaves the
    session usable.

    Attributes:
        tool: Tool that was called.
        kind: ``unknown_tool``, ``invalid_arguments`` or ``failed``.
        message: What went wrong.
        details: Per-field detail from schema validation, when there is any.
    """

    tool: str
    kind: str
    message: str
    details: tuple[dict[str, Any], ...] = ()

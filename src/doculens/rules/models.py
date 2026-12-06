"""Pydantic models for claim bundles, rule hits and decisions.

These are the contracts every later component reads and writes: the MCP tools
(the MCP server) take and return them, and the agent (the agent workflow) emits a
:class:`BundleVerdict`. They are Pydantic rather than dataclasses because they
cross a tool boundary and must validate what arrives.

Two deliberate choices:

* **The policy period is not read off the document.** A real insurer looks the
  period of insurance up in its policy master; only the claim and the invoice
  come from paper. :class:`PolicyRecord` models that lookup, which is also why
  adding policy dates to the v1 claim-form layout was unnecessary.
* **Readability is explicit.** ``DocumentRecord.readable`` and
  ``ocr_confidence`` carry forward what the capture was like, because
  "unreadable document" is a decision rule, not an exception.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DATE_FORMAT = "%d/%m/%Y"
"""Date format used on every rendered document."""


class Decision(str, Enum):
    """The outcome of evaluating a claim bundle."""

    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    ESCALATE = "ESCALATE"


class DocumentKind(str, Enum):
    """Document layouts a bundle can contain.

    Values match the generator's layout names, so a kind is also a
    ``doc_type``.
    """

    CLAIM_FORM = "claim_form"
    INVOICE = "invoice"
    REPAIR_ESTIMATE = "repair_estimate"
    PAN_CARD = "pan_card"
    DRIVING_LICENCE = "driving_licence"


class Evidence(BaseModel):
    """Where a rule looked and what it found.

    A decision that cannot point at a document and a field is not auditable, so
    every :class:`RuleHit` carries at least one of these.

    Attributes:
        doc_id: Document the value came from, or ``None`` for policy-master
            data that came from no document.
        field: Field key, or a short name such as ``policy.end_date``.
        value: The value as the rule saw it.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str | None = None
    field: str
    value: str


class DocumentRecord(BaseModel):
    """One document in a bundle, with its ground-truth fields.

    Attributes:
        doc_id: Identifier, unique within the bundle.
        kind: Which layout this is.
        fields: Ground-truth ``key -> value`` field map.
        text: Ground-truth rendered text.
        readable: False when the capture is too degraded to transcribe. At this
            layer it is set by construction; from the learned vision it is derived from
            measured OCR confidence.
        ocr_confidence: Mean per-word OCR confidence in ``[0, 100]`` once
            measured; ``None`` until then.
        degradation: Degradation applied to the image, ``none`` if clean.
        level: Severity level of that degradation, 0 if clean.
        image_path: Repository-relative path of the rendered page.
        synthetic: Always true. Every record in this project is generated; the
            marker lives here, in metadata, and never on the page itself.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    kind: DocumentKind
    fields: dict[str, str] = Field(default_factory=dict)
    text: str = ""
    readable: bool = True
    ocr_confidence: float | None = Field(default=None, ge=0.0, le=100.0)
    degradation: str = "none"
    level: int = Field(default=0, ge=0)
    image_path: str | None = None
    synthetic: Literal[True] = True

    def get(self, key: str) -> str | None:
        """Return one ground-truth field value.

        Args:
            key: Field key.

        Returns:
            The value, or ``None`` if this layout has no such field.
        """
        return self.fields.get(key)


class PolicyRecord(BaseModel):
    """The insurer's own record of the policy, as looked up from its master.

    Attributes:
        policy_number: The policy this bundle claims against.
        holder_name: Name on the policy.
        start_date: First day of cover.
        end_date: Last day of cover.
        sum_insured_inr: Limit of indemnity in rupees.
        product: Product name, for reference.
    """

    model_config = ConfigDict(frozen=True)

    policy_number: str
    holder_name: str
    start_date: date
    end_date: date
    sum_insured_inr: float = Field(gt=0.0)
    product: str = "Private Car Comprehensive"

    @field_validator("end_date")
    @classmethod
    def _end_after_start(cls, value: date, info: object) -> date:
        """Reject a policy whose cover ends before it begins.

        Args:
            value: The proposed end date.
            info: Pydantic validation context carrying the other fields.

        Returns:
            The validated end date.

        Raises:
            ValueError: If the end date precedes the start date.
        """
        start = getattr(info, "data", {}).get("start_date")
        if start is not None and value < start:
            raise ValueError(f"policy end_date {value} precedes start_date {start}")
        return value


class ClaimBundle(BaseModel):
    """A claim submission: a policy, a claim number and one or more documents.

    Attributes:
        bundle_id: Identifier such as ``bundle_007``.
        claim_number: The claim number being submitted.
        policy: The policy this claim is made against.
        documents: The submitted documents.
        submitted_on: Date the bundle was submitted.
        split: ``train``, ``val`` or ``test``.
    """

    model_config = ConfigDict(frozen=True)

    bundle_id: str
    claim_number: str
    policy: PolicyRecord
    documents: tuple[DocumentRecord, ...] = ()
    submitted_on: date
    split: str = "train"

    def kinds(self) -> set[DocumentKind]:
        """Return the set of document kinds present in this bundle."""
        return {document.kind for document in self.documents}

    def of_kind(self, kind: DocumentKind) -> tuple[DocumentRecord, ...]:
        """Return every document of one kind.

        Args:
            kind: The kind to select.

        Returns:
            The matching documents, in bundle order.
        """
        return tuple(d for d in self.documents if d.kind == kind)

    def field_values(self, key: str) -> list[tuple[str, str]]:
        """Return every ``(doc_id, value)`` pair carrying a given field key.

        Args:
            key: Field key to collect.

        Returns:
            One pair per document that has the field with a non-empty value.
        """
        return [(d.doc_id, d.fields[key]) for d in self.documents if d.fields.get(key)]


class RuleHit(BaseModel):
    """One rule that fired, with the evidence it fired on.

    Attributes:
        rule_id: Clause identifier, for example ``POL-017``. Must resolve to a
            clause in the RAG corpus, which a test enforces.
        check: Name of the registered check that produced the hit.
        outcome: What this rule asks for on its own.
        message: Human-readable explanation.
        evidence: What the rule looked at.
    """

    model_config = ConfigDict(frozen=True)

    rule_id: str
    check: str
    outcome: Decision
    message: str
    evidence: tuple[Evidence, ...] = ()


class BundleVerdict(BaseModel):
    """The decision on a bundle and the rules that justify it.

    Attributes:
        bundle_id: The bundle this verdict is for.
        decision: The resolved decision.
        rule_ids: Clause ids of the hits that determined ``decision``, sorted.
        hits: Every rule that fired, including ones the precedence order did
            not act on, so an auditor sees the full picture.
        engine: What produced this verdict, for example
            ``rules:configs/rules.yaml``. Required by the project rule that
            every result is labelled with the engine that produced it.
    """

    model_config = ConfigDict(frozen=True)

    bundle_id: str
    decision: Decision
    rule_ids: tuple[str, ...] = ()
    hits: tuple[RuleHit, ...] = ()
    engine: str = "rules"

    @property
    def cited_rule_ids(self) -> tuple[str, ...]:
        """Return the sorted unique clause ids this verdict relies on."""
        return tuple(sorted(set(self.rule_ids)))

    @property
    def all_rule_ids(self) -> tuple[str, ...]:
        """Return every clause id that fired, sorted.

        Wider than :attr:`cited_rule_ids`, which is only the subset whose
        outcome matched the resolved decision. The two differ when rules of
        different severities fire on the same bundle: an expired policy asking
        to reject and a name mismatch asking to escalate both appear here,
        while only the escalation justifies the decision.
        """
        return tuple(sorted({hit.rule_id for hit in self.hits}))

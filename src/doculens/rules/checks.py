"""The registered checks a YAML rule can invoke.

A rule in ``configs/rules.yaml`` names a check from :data:`CHECK_REGISTRY` and
supplies its parameters. Checks are named functions rather than expressions
evaluated from the config on purpose: document text is untrusted input, and a
config that could evaluate arbitrary expressions over it would be a way to turn
page content into executed code.

A check returns the evidence it fired on, or ``None`` when the rule does not
apply. It never decides the outcome; the outcome comes from the rule's
declaration, so the policy lives in YAML and only the detection lives here.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from typing import Any

from doculens.rules.models import (
    DATE_FORMAT,
    ClaimBundle,
    DocumentKind,
    DocumentRecord,
    Evidence,
)

logger = logging.getLogger(__name__)

CheckResult = tuple[Evidence, ...] | None
"""Evidence when the rule fires, ``None`` when it does not apply."""

Check = Callable[[ClaimBundle, Mapping[str, Any]], CheckResult]
"""Signature of a registered check."""

CHECK_REGISTRY: dict[str, Check] = {}
"""Name to check function. Rules reference checks by these names."""

_NAME_FIELDS = ("insured_name", "customer_name", "holder_name")
"""Field keys under which the different layouts record a person's name."""

_NON_NAME = re.compile(r"[^a-z ]+")
_SPACES = re.compile(r"\s+")
_HONORIFICS = frozenset({"mr", "mrs", "ms", "miss", "dr", "shri", "smt", "sri", "md"})


class RuleCheckError(ValueError):
    """Raised when a rule names an unknown check or omits a parameter."""


def register_check(name: str) -> Callable[[Check], Check]:
    """Return a decorator registering a check under ``name``.

    Args:
        name: Name a rule will use to reference this check.

    Returns:
        A decorator that registers and returns the function unchanged.

    Raises:
        RuleCheckError: If the name is already registered.
    """

    def decorator(function: Check) -> Check:
        if name in CHECK_REGISTRY:
            raise RuleCheckError(f"check {name!r} is already registered")
        CHECK_REGISTRY[name] = function
        return function

    return decorator


def get_check(name: str) -> Check:
    """Return a registered check.

    Args:
        name: Registered check name.

    Returns:
        The check function.

    Raises:
        RuleCheckError: If no check is registered under that name.
    """
    if name not in CHECK_REGISTRY:
        raise RuleCheckError(f"unknown check {name!r}; registered: {sorted(CHECK_REGISTRY)}")
    return CHECK_REGISTRY[name]


def parse_inr(value: str) -> float | None:
    """Parse a rupee amount as rendered by the generator.

    Args:
        value: A string such as ``INR 1,15,299.55``.

    Returns:
        The amount in rupees, or ``None`` if it cannot be parsed.
    """
    digits = value.replace("INR", "").replace(",", "").strip()
    try:
        return float(digits)
    except ValueError:
        logger.debug("could not parse amount %r", value)
        return None


def parse_doc_date(value: str) -> date | None:
    """Parse a date as rendered on a document.

    Args:
        value: A string such as ``23/11/2025``.

    Returns:
        The date, or ``None`` if it cannot be parsed. A malformed date is a
        data-quality problem for a rule to report, never an exception that
        aborts evaluation of the whole bundle.
    """
    try:
        return datetime.strptime(value.strip(), DATE_FORMAT).date()
    except ValueError:
        logger.debug("could not parse date %r", value)
        return None


def normalise_name(value: str) -> str:
    """Reduce a person's name to a comparable form.

    Lower-cases, drops punctuation and honorifics, and sorts the remaining
    words, so ``Dr. Kashish Saraf`` and ``SARAF KASHISH`` compare equal while
    two genuinely different people still differ.

    Args:
        value: Name as printed on a document.

    Returns:
        The normalised comparison key.
    """
    cleaned = _NON_NAME.sub(" ", value.lower())
    words = [w for w in _SPACES.sub(" ", cleaned).split() if w and w not in _HONORIFICS]
    return " ".join(sorted(words))


def _require(params: Mapping[str, Any], key: str, check: str) -> Any:
    """Return a required rule parameter.

    Args:
        params: The rule's ``params`` mapping.
        key: Parameter name.
        check: Check name, for the error message.

    Returns:
        The parameter value.

    Raises:
        RuleCheckError: If the parameter is absent.
    """
    if key not in params:
        raise RuleCheckError(f"check {check!r} requires parameter {key!r}")
    return params[key]


def decisive_claim_amount(
    documents: Sequence[DocumentRecord],
) -> tuple[str, str, float] | None:
    """Return the amount a limit check must be judged against.

    The invoice total is what the insurer actually pays, so it is
    authoritative when present; the claim form's stated amount and then the
    estimate are the fallbacks.

    This is public and takes plain documents rather than a bundle because the
    bundle generator needs the *same* definition when it constructs a
    limit-breach case. Deriving the sum insured from, say, the largest amount
    on any document instead lets the generator build a bundle it believes
    breaches the limit while this check, looking at the invoice, disagrees.

    Args:
        documents: The documents to inspect.

    Returns:
        ``(doc_id, field, amount)``, or ``None`` if no amount is present.
    """
    for kind, key in (
        (DocumentKind.INVOICE, "total_amount"),
        (DocumentKind.CLAIM_FORM, "claim_amount"),
        (DocumentKind.REPAIR_ESTIMATE, "total_estimate"),
    ):
        for document in documents:
            if document.kind is not kind:
                continue
            raw = document.get(key)
            if raw is None:
                continue
            amount = parse_inr(raw)
            if amount is not None:
                return document.doc_id, key, amount
    return None


@register_check("missing_required_document")
def missing_required_document(bundle: ClaimBundle, params: Mapping[str, Any]) -> CheckResult:
    """Fire when a document kind the product requires is absent.

    Args:
        bundle: The bundle to check.
        params: ``required_kinds``, a list of document-kind names.

    Returns:
        One evidence item per missing kind, or ``None`` if all are present.
    """
    required = [str(k) for k in _require(params, "required_kinds", "missing_required_document")]
    present = {kind.value for kind in bundle.kinds()}
    missing = [kind for kind in required if kind not in present]
    if not missing:
        return None
    return tuple(
        Evidence(doc_id=None, field="bundle.documents", value=f"missing {kind}") for kind in missing
    )


@register_check("policy_expired")
def policy_expired(bundle: ClaimBundle, params: Mapping[str, Any]) -> CheckResult:
    """Fire when the loss or submission falls after cover ended.

    Args:
        bundle: The bundle to check.
        params: Unused.

    Returns:
        Evidence naming the policy end date and the date compared against it,
        or ``None`` while the policy was still in force.
    """
    del params
    reference, reference_field = _reference_date(bundle)
    if reference <= bundle.policy.end_date:
        return None
    return (
        Evidence(doc_id=None, field="policy.end_date", value=bundle.policy.end_date.isoformat()),
        Evidence(doc_id=None, field=reference_field, value=reference.isoformat()),
    )


def _reference_date(bundle: ClaimBundle) -> tuple[date, str]:
    """Return the date a policy period is judged against.

    The date of accident is the event that must fall within cover; submission
    date is the fallback when no claim form is present.

    Args:
        bundle: The bundle to inspect.

    Returns:
        ``(date, field name)``.
    """
    for document in bundle.of_kind(DocumentKind.CLAIM_FORM):
        raw = document.get("accident_date")
        parsed = parse_doc_date(raw) if raw else None
        if parsed is not None:
            return parsed, "claim_form.accident_date"
    return bundle.submitted_on, "bundle.submitted_on"


@register_check("amount_above_limit")
def amount_above_limit(bundle: ClaimBundle, params: Mapping[str, Any]) -> CheckResult:
    """Fire when the claimed amount exceeds the sum insured.

    Args:
        bundle: The bundle to check.
        params: Optional ``tolerance_inr``, an allowance for rounding.

    Returns:
        Evidence naming the amount and the limit, or ``None`` if within limit
        or if no amount could be read.
    """
    found = decisive_claim_amount(bundle.documents)
    if found is None:
        return None
    doc_id, field, amount = found
    tolerance = float(params.get("tolerance_inr", 0.0))
    if amount <= bundle.policy.sum_insured_inr + tolerance:
        return None
    return (
        Evidence(doc_id=doc_id, field=field, value=f"{amount:.2f}"),
        Evidence(
            doc_id=None,
            field="policy.sum_insured_inr",
            value=f"{bundle.policy.sum_insured_inr:.2f}",
        ),
    )


@register_check("name_mismatch")
def name_mismatch(bundle: ClaimBundle, params: Mapping[str, Any]) -> CheckResult:
    """Fire when documents disagree about whose claim this is.

    Args:
        bundle: The bundle to check.
        params: Optional ``fields``, overriding which keys hold a name.

    Returns:
        Evidence listing each distinct name, or ``None`` when fewer than two
        documents carry a name or they all agree.
    """
    keys = [str(k) for k in params.get("fields", _NAME_FIELDS)]
    found: list[tuple[str, str]] = []
    for key in keys:
        found.extend((doc_id, value) for doc_id, value in bundle.field_values(key))
    if len(found) < 2:
        return None
    if len({normalise_name(value) for _, value in found}) == 1:
        return None
    return tuple(Evidence(doc_id=doc_id, field="name", value=value) for doc_id, value in found)


@register_check("invoice_date_before_policy_start")
def invoice_date_before_policy_start(bundle: ClaimBundle, params: Mapping[str, Any]) -> CheckResult:
    """Fire when repair paperwork predates the start of cover.

    Args:
        bundle: The bundle to check.
        params: Unused.

    Returns:
        Evidence naming the offending date and the policy start, or ``None``.
    """
    del params
    offending: list[Evidence] = []
    for kind, key in (
        (DocumentKind.INVOICE, "invoice_date"),
        (DocumentKind.REPAIR_ESTIMATE, "estimate_date"),
    ):
        for document in bundle.of_kind(kind):
            raw = document.get(key)
            parsed = parse_doc_date(raw) if raw else None
            if parsed is not None and parsed < bundle.policy.start_date:
                offending.append(Evidence(doc_id=document.doc_id, field=key, value=raw or ""))
    if not offending:
        return None
    return (
        *offending,
        Evidence(
            doc_id=None, field="policy.start_date", value=bundle.policy.start_date.isoformat()
        ),
    )


@register_check("duplicate_claim_number")
def duplicate_claim_number(bundle: ClaimBundle, params: Mapping[str, Any]) -> CheckResult:
    """Fire when this claim number has already been submitted.

    The history of previously seen claim numbers is supplied by the engine as
    the ``seen_claim_numbers`` parameter rather than looked up here, so the
    check stays pure and testable.

    Args:
        bundle: The bundle to check.
        params: ``seen_claim_numbers``, an iterable of prior claim numbers.

    Returns:
        Evidence naming the repeated claim number, or ``None``.
    """
    seen = {str(number) for number in params.get("seen_claim_numbers", ())}
    if bundle.claim_number not in seen:
        return None
    return (Evidence(doc_id=None, field="bundle.claim_number", value=bundle.claim_number),)


@register_check("unreadable_document")
def unreadable_document(bundle: ClaimBundle, params: Mapping[str, Any]) -> CheckResult:
    """Fire when a document cannot be read well enough to rely on.

    Args:
        bundle: The bundle to check.
        params: Optional ``min_confidence``, the mean per-word OCR confidence
            below which a document counts as unreadable once confidence is
            being measured.

    Returns:
        Evidence naming each unreadable document, or ``None``.
    """
    threshold = params.get("min_confidence")
    offending: list[Evidence] = []
    for document in bundle.documents:
        if not document.readable:
            offending.append(Evidence(doc_id=document.doc_id, field="readable", value="false"))
        elif (
            threshold is not None
            and document.ocr_confidence is not None
            and document.ocr_confidence < float(threshold)
        ):
            offending.append(
                Evidence(
                    doc_id=document.doc_id,
                    field="ocr_confidence",
                    value=f"{document.ocr_confidence:.1f}",
                )
            )
    return tuple(offending) or None

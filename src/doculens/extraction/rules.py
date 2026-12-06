"""Rule-based extraction: labels, sections and value patterns over the transcript.

This is the extractor the full-test-set numbers come from. It is deterministic,
costs nothing, needs no key and no network, and it reproduces exactly -- which
is why docs/DESIGN_DECISIONS.md reserves the whole test set for it and gives the LLM a labelled
sample beside it rather than instead of it.

Both generated layouts print ``Label: Value`` one field per line, so the spine
of this extractor is a label lookup. Three things make it more than a
dictionary:

**Labels are matched on their letters and digits only.** ``PIN Code``,
``PINCode`` and ``PIN  Code.`` all reduce to ``pincode``. OCR damages
punctuation and spacing far more often than it damages letters, so throwing
both away before matching recovers a large share of degraded pages at no risk
of confusing two different labels.

**Sections disambiguate labels that repeat.** A claim form prints ``Place:``
and ``Date:`` under ``DECLARATION`` having already printed the accident's place
and date above; the bare labels are genuinely ambiguous and only position
resolves them. The all-capitals banner lines are tracked as we go, so
``Place:`` under ``DECLARATION`` becomes ``declaration_place`` and nothing
else. This is the "layout heuristic" part, done on the text's structure
because that is where the structure survives.

**Value patterns are checked, not trusted.** Where a field has a known shape --
a policy number, a GSTIN, a date, an amount -- the pattern is used to pull the
value out of a noisy line and to decide confidence. A value that matches its
pattern is reported at high confidence; one that does not is still reported,
at low confidence, because the agent workflow escalates on low confidence and silently
dropping the field would deny it the chance.

Every known key for the document type appears in the result, with ``None``
where nothing was found. A missing field has to be visible to be escalated on.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from doculens.extraction.base import (
    ExtractedField,
    ExtractionRequest,
    ExtractionResult,
    find_span,
)
from doculens.extraction.schemas import SchemaError, field_keys

logger = logging.getLogger(__name__)

_LABEL_NOISE = re.compile(r"[^a-z0-9]+")
_SECTION = re.compile(r"^[A-Z][A-Z .&-]{3,}$")
"""An all-capitals banner line.

Digits and slashes are excluded deliberately. The first version of this
pattern allowed them, which quietly classified ``INV/2025/88035``,
``02WZDOT8163T9ZN`` and ``MH 07 DN 3514`` as section headings -- so every
PaddleOCR transcript, where values sit on their own line, lost exactly the
identifier fields. No real banner in either layout contains a digit.
"""

_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")

CONFIDENCE_PATTERN_OK = 0.95
"""Label matched and the value matched its expected shape."""

CONFIDENCE_NO_PATTERN = 0.75
"""Label matched; the field has no checkable shape (a name, an address)."""

CONFIDENCE_PATTERN_FAILED = 0.40
"""Label matched but the value does not look right. Reported, not dropped."""

# Value shapes. Anchored loosely on purpose: the job is to find the value
# inside a line that OCR may have added noise to, not to reject the line.
_DATE = re.compile(r"\d{2}\s*/\s*\d{2}\s*/\s*\d{4}")
_AMOUNT = re.compile(r"(?:INR|Rs\.?)\s*[\d,]+(?:\.\d{2})?", re.IGNORECASE)
_POLICY = re.compile(r"POL-[A-Z]{2}-\d{4}-\d{4,}", re.IGNORECASE)
_CLAIM = re.compile(r"CLM\s*/\s*\d{4}\s*/\s*\d{4,}", re.IGNORECASE)
_INVOICE = re.compile(r"INV\s*/\s*\d{4}\s*/\s*\d{4,}", re.IGNORECASE)
_GSTIN = re.compile(r"\b[0-9A-Z]{15}\b")
_PINCODE = re.compile(r"\b\d{6}\b")
_PHONE = re.compile(r"\+?\s*91\s*\d{10}|\b\d{10}\b")
_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[A-Za-z]{2,}")
_REGISTRATION = re.compile(r"\b[A-Z]{2}\s*\d{2}\s*[A-Z]{1,2}\s*\d{3,4}\b")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_ODOMETER = re.compile(r"\d[\d,]*\s*km\b", re.IGNORECASE)
_MONTHS = re.compile(r"\d+\s*months?\b", re.IGNORECASE)
_ENGINE = re.compile(r"\b[0-9A-Z]{6,}\b")

# Selection-only patterns: they say which candidate line is the right one,
# and the whole line is then the value.
_INSURER = re.compile(r"\b(?:INSURANCE|ASSURANCE)\b", re.IGNORECASE)
_STREET = re.compile(r"\d[^,]*,\s*\S")


@dataclass(frozen=True)
class FieldRule:
    """How to find one field in a transcript.

    Attributes:
        key: The schema field key this rule produces.
        labels: Printed label aliases. Compared after reducing both sides to
            letters and digits, so punctuation and spacing damage is absorbed.
        pattern: Expected value shape, or ``None`` when the field is free text.
        section: All-capitals section the label must appear under, for labels
            that repeat within a document. ``None`` means anywhere.
        extract: Whether the pattern's match *is* the value. True for
            identifiers, dates and amounts, where the match is exactly what
            should be reported. False where the pattern only identifies the
            right candidate line and the whole line is the value -- an address
            matched on "digits then a comma" would otherwise lose the
            ``H.No.`` that precedes it.
    """

    key: str
    labels: tuple[str, ...]
    pattern: re.Pattern[str] | None = None
    section: str | None = None
    extract: bool = True


CLAIM_FORM_RULES: tuple[FieldRule, ...] = (
    FieldRule("policy_number", ("Policy Number",), _POLICY),
    FieldRule("claim_number", ("Claim Number",), _CLAIM),
    FieldRule("claim_date", ("Date of Intimation",), _DATE),
    FieldRule("policy_type", ("Policy Type",)),
    FieldRule("insured_name", ("Policyholder Name", "Insured Name")),
    FieldRule("contact_number", ("Contact Number",), _PHONE),
    FieldRule("email", ("Email Address", "Email"), _EMAIL),
    FieldRule("address_line", ("Address",), _STREET, extract=False),
    FieldRule("city", ("City",)),
    FieldRule("state", ("State",)),
    FieldRule("pincode", ("PIN Code", "Pincode"), _PINCODE),
    FieldRule("vehicle_registration", ("Registration Number",), _REGISTRATION),
    FieldRule("vehicle_make", ("Make",)),
    FieldRule("vehicle_model", ("Model",)),
    FieldRule("manufacture_year", ("Year of Manufacture",), _YEAR),
    FieldRule("engine_number", ("Engine Number",), _ENGINE),
    FieldRule("accident_date", ("Date of Accident",), _DATE),
    FieldRule("accident_place", ("Place of Accident",)),
    FieldRule("nature_of_loss", ("Nature of Loss",)),
    FieldRule("estimated_loss", ("Estimated Loss",), _AMOUNT),
    FieldRule("claim_amount", ("Amount Claimed",), _AMOUNT),
    FieldRule("survey_status", ("Survey Status",)),
    FieldRule("surveyor_name", ("Surveyor Name",)),
    # Ambiguous on their own: the accident's place and date are printed above
    # under LOSS DETAILS with fuller labels. Only the section separates these.
    FieldRule("declaration_place", ("Place",), None, "DECLARATION"),
    FieldRule("declaration_date", ("Date",), _DATE, "DECLARATION"),
    FieldRule("declaration_signatory", ("Signature of Insured", "Signature")),
)

INVOICE_RULES: tuple[FieldRule, ...] = (
    FieldRule("invoice_number", ("Invoice Number",), _INVOICE),
    FieldRule("invoice_date", ("Invoice Date",), _DATE),
    FieldRule("gstin", ("GSTIN", "GST IN", "GST Number"), _GSTIN),
    FieldRule("workshop_address", ("Workshop Address",), _STREET, extract=False),
    FieldRule("workshop_city", ("City",)),
    FieldRule("customer_name", ("Customer Name",)),
    FieldRule("contact_number", ("Contact Number",), _PHONE),
    FieldRule("policy_number", ("Policy Number",), _POLICY),
    FieldRule("claim_number", ("Claim Number",), _CLAIM),
    FieldRule("insurer_name", ("Insurer", "Insurer Name"), _INSURER, extract=False),
    FieldRule("vehicle_registration", ("Registration Number",), _REGISTRATION),
    FieldRule("vehicle_make_model", ("Make and Model",)),
    FieldRule("odometer_km", ("Odometer Reading",), _ODOMETER),
    FieldRule("labour_charges", ("Labour Charges",), _AMOUNT),
    FieldRule("parts_cost", ("Spare Parts Cost", "Parts Cost"), _AMOUNT),
    FieldRule("subtotal", ("Subtotal",), _AMOUNT),
    FieldRule("cgst", ("CGST",), _AMOUNT),
    FieldRule("sgst", ("SGST",), _AMOUNT),
    FieldRule("total_amount", ("Total Amount Payable", "Total Amount"), _AMOUNT),
    FieldRule("payment_mode", ("Payment Mode",)),
    FieldRule("authorised_by", ("Authorised By", "Authorized By")),
    FieldRule("warranty_months", ("Parts Warranty", "Warranty"), _MONTHS),
    FieldRule("delivery_date", ("Vehicle Delivery Date", "Delivery Date"), _DATE),
    FieldRule("service_advisor", ("Service Advisor",)),
)

_ESTIMATE = re.compile(r"EST\s*/\s*\d{4}\s*/\s*\d{4,}", re.IGNORECASE)
_ACCOUNT = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_VERIFICATION = re.compile(r"\bVR\d{6,}\b", re.IGNORECASE)
_LICENCE = re.compile(r"\b[A-Z]{2}-\d{2}-\d{4}-\d{4,}\b", re.IGNORECASE)
_BLOOD = re.compile(r"\b(?:A|B|AB|O)[+-]\b")
_DAYS = re.compile(r"\d+\s*days?\b", re.IGNORECASE)
_COUNT = re.compile(r"\b\d{1,2}\b")

REPAIR_ESTIMATE_RULES: tuple[FieldRule, ...] = (
    FieldRule("estimate_number", ("Estimate Number",), _ESTIMATE),
    FieldRule("estimate_date", ("Estimate Date",), _DATE),
    FieldRule("validity_days", ("Estimate Valid For", "Valid For"), _DAYS),
    FieldRule("workshop_city", ("Workshop City",)),
    FieldRule("customer_name", ("Customer Name",)),
    FieldRule("policy_number", ("Policy Number",), _POLICY),
    FieldRule("claim_number", ("Claim Number",), _CLAIM),
    FieldRule("insurer_name", ("Insurer", "Insurer Name"), _INSURER, extract=False),
    FieldRule("vehicle_registration", ("Registration Number",), _REGISTRATION),
    FieldRule("vehicle_make_model", ("Make and Model",)),
    FieldRule("odometer_km", ("Odometer Reading",), _ODOMETER),
    FieldRule("nature_of_loss", ("Nature of Loss",)),
    FieldRule("panels_affected", ("Panels Affected",), _COUNT),
    FieldRule("labour_estimate", ("Estimated Labour",), _AMOUNT),
    FieldRule("parts_estimate", ("Estimated Parts",), _AMOUNT),
    FieldRule("total_estimate", ("Total Estimated Cost",), _AMOUNT),
    FieldRule("assessor_name", ("Assessed By",)),
    FieldRule("assessment_status", ("Assessment Status",)),
)

# Both identity layouts print a bare `Name:` and a bare `Date of Issue:`, and
# the driving licence prints two dates. The labels are distinct enough within
# a layout that no section gate is needed, but they overlap *between* layouts,
# which is why rules are selected by document type rather than merged.
PAN_CARD_RULES: tuple[FieldRule, ...] = (
    FieldRule("account_number", ("Account Number",), _ACCOUNT),
    FieldRule("record_type", ("Record Type",)),
    FieldRule("issue_date", ("Date of Issue",), _DATE),
    FieldRule("record_status", ("Record Status",)),
    FieldRule("holder_name", ("Name",)),
    FieldRule("guardian_name", ("Parent or Guardian Name", "Guardian Name")),
    FieldRule("date_of_birth", ("Date of Birth",), _DATE),
    FieldRule("issuing_office", ("Issuing Office",)),
    FieldRule("verification_reference", ("Verification Reference",), _VERIFICATION),
)

DRIVING_LICENCE_RULES: tuple[FieldRule, ...] = (
    FieldRule("licence_number", ("Licence Number", "License Number"), _LICENCE),
    FieldRule("issue_date", ("Date of Issue",), _DATE),
    FieldRule("valid_till", ("Valid Till",), _DATE),
    FieldRule("vehicle_classes", ("Classes of Vehicle",)),
    FieldRule("holder_name", ("Name",)),
    FieldRule("guardian_name", ("Son or Daughter of", "Son or Daughter Of")),
    FieldRule("date_of_birth", ("Date of Birth",), _DATE),
    FieldRule("blood_group", ("Blood Group",), _BLOOD),
    FieldRule("address_line", ("Address",), _STREET, extract=False),
    FieldRule("city", ("City",)),
    FieldRule("pincode", ("PIN Code", "Pincode"), _PINCODE),
    FieldRule("endorsements", ("Endorsements",)),
    FieldRule("issuing_office", ("Issuing Office",)),
)

RULES: dict[str, tuple[FieldRule, ...]] = {
    "claim_form": CLAIM_FORM_RULES,
    "invoice": INVOICE_RULES,
    "repair_estimate": REPAIR_ESTIMATE_RULES,
    "pan_card": PAN_CARD_RULES,
    "driving_licence": DRIVING_LICENCE_RULES,
}
"""``doc_type -> rules``, in the order the fields are printed."""


def label_token(text: str) -> str:
    """Reduce a label to its letters and digits, lowercased.

    Args:
        text: A printed label, possibly damaged by OCR.

    Returns:
        The comparison token, for example ``pincode`` for ``PIN Code``.
    """
    return _LABEL_NOISE.sub("", text.casefold())


def _strip_label_suffix(label: str) -> str:
    """Drop a trailing rate or qualifier from a label.

    ``CGST @ 9%`` is the same field as ``CGST``; the rate is decoration. Done
    before tokenising so the rate's digits cannot leak into the token and stop
    it matching.

    Args:
        label: The raw label text.

    Returns:
        The label without a trailing ``@ ...`` qualifier.
    """
    return label.split("@", 1)[0] if "@" in label else label


@dataclass(frozen=True)
class Row:
    """One transcript line, classified.

    Attributes:
        text: The stripped line.
        label: Label part before the separator, or ``None`` if the line has no
            separator.
        inline_value: Text after the separator, or ``None`` when there is none.
        section: The most recent all-capitals banner above this line.
        is_section: Whether this line *is* such a banner.
    """

    text: str
    label: str | None
    inline_value: str | None
    section: str | None
    is_section: bool


def split_lines(transcript: str) -> list[Row]:
    """Classify every non-empty line of a transcript.

    Section banners are kept in the list rather than dropped, because
    neighbouring lines are what resolve a detached value and removing a line
    would make two non-adjacent lines look adjacent.

    Args:
        transcript: The OCR text.

    Returns:
        One :class:`Row` per non-empty line, in order.
    """
    rows: list[Row] = []
    section: str | None = None
    for raw in transcript.splitlines():
        line = raw.strip()
        if not line:
            continue
        if ":" not in line and _SECTION.match(line):
            section = line
            rows.append(Row(line, None, None, section, True))
            continue
        label: str | None = None
        inline: str | None = None
        if ":" in line:
            head, tail = line.split(":", 1)
            label = head.strip()
            candidate = tail.strip()
            # `Workshop Address:.` carries a stray full stop, not a value. An
            # inline value has to contain a letter or a digit, or the detached
            # value on a neighbouring line never gets a chance.
            inline = candidate if candidate and _HAS_ALNUM.search(candidate) else None
        rows.append(Row(line, label, inline, section, False))
    return rows


def _known_labels(doc_type: str) -> set[str]:
    """Return every label token used by a document type's rules.

    Args:
        doc_type: The document type.

    Returns:
        The label tokens, used to tell a detached value from another label.
    """
    return {label_token(alias) for rule in RULES.get(doc_type, ()) for alias in rule.labels}


def _is_value_line(row: Row, known: set[str]) -> bool:
    """Report whether a row could be a detached value rather than a label.

    Args:
        row: The row to judge.
        known: Label tokens for this document type.

    Returns:
        Whether the row looks like a bare value.
    """
    if row.is_section or not row.text:
        return False
    if row.label is not None and label_token(_strip_label_suffix(row.label)) in known:
        return False
    return row.label is None or row.inline_value is None


def _neighbour_values(
    rows: list[Row],
    index: int,
    known: set[str],
    claimed: set[int],
) -> list[tuple[int, str, bool]]:
    """Return candidate detached values adjacent to ``rows[index]``.

    PaddleOCR detects the label and the value as separate text regions, so the
    value lands on its own line -- usually the next one, but sometimes the
    previous one, because the regions are sorted geometrically and a value box
    can sort above its label. Both directions are offered, next first.

    Args:
        rows: All rows.
        index: Index of the row whose label matched.
        known: Label tokens for this document type.
        claimed: Row indices already used as some other field's value. A line
            is one field's value, not two: without this, an invoice whose
            address and city both sit above their labels reports the city as
            both.

    Returns:
        ``(row index, text, looked like a banner)`` triples, best first.
    """
    preferred: list[tuple[int, str, bool]] = []
    fallback: list[tuple[int, str, bool]] = []
    for step in (1, -1):
        probe = index + step
        if not 0 <= probe < len(rows) or probe in claimed:
            continue
        row = rows[probe]
        if _is_value_line(row, known):
            preferred.append((probe, row.text, False))
        elif row.is_section:
            # A value can legitimately look like a banner: an invoice's
            # `Insurer:` is followed by `BHARAT GENERAL INSURANCE CO. LTD.`,
            # which is all capitals. Offered last and only to a rule whose
            # pattern matches it.
            fallback.append((probe, row.text, True))
    return preferred + fallback


def _value_from(
    candidates: list[tuple[int, str, bool]],
    rule: FieldRule,
) -> tuple[str | None, float, int | None]:
    """Choose a value from candidate lines and score how plausible it is.

    When the field has a known shape, the pattern decides *which* candidate
    wins rather than merely scoring the first one. That is what resolves
    PaddleOCR's geometric ordering: of the lines either side of ``Claim
    Number:``, only one looks like ``CLM/2025/6609140``, so no guess about
    reading order is needed.

    Args:
        candidates: ``(row index, text, is banner)`` triples, best first. A
            row index of ``-1`` marks the label's own inline value, which can
            never be claimed by another field.
        rule: The rule whose label matched.

    Returns:
        ``(value, confidence, row index used)``. The index is ``None`` when
        nothing was usable and ``-1`` for an inline value.
    """
    usable = [(index, text, banner) for index, text, banner in candidates if text and text.strip()]
    if not usable:
        return None, 0.0, None
    if rule.pattern is not None:
        for index, text, _banner in usable:
            match = rule.pattern.search(text)
            if match:
                value = match.group(0) if rule.extract else text
                return value.strip(), CONFIDENCE_PATTERN_OK, index
    # A banner-looking line is only ever accepted when a pattern vouched for
    # it above. Otherwise `Invoice Number:` followed by the `INVOICE DETAILS`
    # heading would report the heading as the invoice number.
    plain = [(index, text) for index, text, banner in usable if not banner]
    if not plain:
        return None, 0.0, None
    index, text = plain[0]
    if rule.pattern is None:
        return text, CONFIDENCE_NO_PATTERN, index
    # Keep the best available reading: a value that fails its shape check is
    # still the best reading available, and reporting it at low confidence lets
    # The agent workflow escalate instead of seeing a silently absent field.
    return text, CONFIDENCE_PATTERN_FAILED, index


class RulesExtractor:
    """Label-and-pattern field extractor over an OCR transcript."""

    name = "rules"

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        """Extract every known field for the document's type.

        Args:
            request: The document, its type and its transcript.

        Returns:
            One :class:`~doculens.extraction.base.ExtractedField` per known
            key, with ``value=None`` where nothing matched.

        Raises:
            SchemaError: If the document type has no field schema.
        """
        rules = RULES.get(request.doc_type)
        if rules is None:
            raise SchemaError(
                f"no extraction rules for doc_type {request.doc_type!r}; known: {list(RULES)}"
            )

        rows = split_lines(request.text)
        known = _known_labels(request.doc_type)
        found: dict[str, tuple[str, float]] = {}
        claimed: set[int] = set()
        for rule in rules:
            wanted = {label_token(alias) for alias in rule.labels}
            for index, row in enumerate(rows):
                if row.label is None or row.is_section:
                    continue
                if rule.section is not None and row.section != rule.section:
                    continue
                if label_token(_strip_label_suffix(row.label)) not in wanted:
                    continue
                candidates: list[tuple[int, str, bool]] = []
                if row.inline_value:
                    candidates.append((-1, row.inline_value, False))
                candidates += _neighbour_values(rows, index, known, claimed)
                value, confidence, used = _value_from(candidates, rule)
                if value is not None and rule.key not in found:
                    found[rule.key] = (value, confidence)
                    if used is not None and used >= 0:
                        claimed.add(used)
                break

        fields = []
        for key in field_keys(request.doc_type):
            value, confidence = found.get(key, (None, 0.0))
            fields.append(
                ExtractedField(
                    key=key,
                    value=value,
                    confidence=confidence,
                    span=find_span(request.text, value) if value else None,
                )
            )
        logger.debug(
            "rules extraction: doc=%s type=%s found=%d/%d",
            request.doc_id,
            request.doc_type,
            sum(1 for f in fields if f.value is not None),
            len(fields),
        )
        return ExtractionResult(
            doc_id=request.doc_id,
            doc_type=request.doc_type,
            extractor=self.name,
            ocr_source=request.ocr_source,
            fields=tuple(fields),
        )

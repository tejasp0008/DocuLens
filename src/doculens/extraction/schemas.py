"""Per-document-type field schemas, with the keys pinned and each one described.

The llm follow-up work found the reason this module exists. The same model, on the same
prompt, returned ``key='total_payable'`` under ``json_object`` and
``key='Total Amount Payable'`` under ``json_schema``: two names for one field.
A free-text key means nothing downstream can match an extracted field to the
generator's ground truth without fuzzy matching, and a field-level accuracy
computed through a fuzzy matcher measures the matcher as much as the extractor.

So the keys are **not** free text here. Each document type gets a Pydantic
model whose attribute names are exactly the generator's JSON keys, with
``extra="forbid"``, which makes an unknown key a validation error rather than a
silent mismatch. Every field carries a one-line ``description``, so the model
is told what a field means instead of inferring it from the name --
``authorised_by`` and ``service_advisor`` are both people on an invoice, and
nothing in the names says which is which.

:data:`LooseExtraction` is the deliberately unconstrained counterpart, kept
because docs/DESIGN_DECISIONS.md requires the effect of constraining the keys to be *measured*
rather than assumed. It is the same request with ``key: str``.

Values are ``str | None``. ``None`` means "not on the page, or unreadable", and
is always preferable to a guess: a missing field escalates in the agent workflow,
whereas an invented one is a wrong answer that looks like a right one. The
strict JSON mode requires every key to be present, so absence is carried in
the value rather than by omission -- see
:mod:`doculens.llm.schema_tools`.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, create_model

DOC_TYPES = ("claim_form", "invoice", "repair_estimate", "pan_card", "driving_licence")
"""Document types the generator produces, and therefore the ones with schemas.

``claim_form`` and ``invoice`` are the only two in the standalone corpus.
``pan_card`` and ``driving_licence`` appear only inside claim bundles, and
``repair_estimate`` appears only in the classifier corpus -- which stores
images and no field supervision, so it has a schema here but no scored
documents. See docs/DESIGN_DECISIONS.md.
"""


FIELD_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "claim_form": {
        "policy_number": "Insurance policy number, e.g. POL-TN-2020-772247.",
        "claim_number": "Claim reference, e.g. CLM/2022/9149733.",
        "claim_date": "Date the claim was intimated, as printed (DD/MM/YYYY).",
        "policy_type": "Policy product name, e.g. 'Private Car Comprehensive'.",
        "insured_name": "Full name of the policyholder.",
        "contact_number": "Phone number of the insured, including any +91 prefix.",
        "email": "Email address of the insured.",
        "address_line": "Street address of the insured, without city or state.",
        "city": "City of the insured's address.",
        "state": "State of the insured's address.",
        "pincode": "Six-digit postal PIN code.",
        "vehicle_registration": "Vehicle registration plate, e.g. MH 02 CG 4811.",
        "vehicle_make": "Vehicle manufacturer only, e.g. Toyota.",
        "vehicle_model": "Vehicle model only, e.g. Etios.",
        "manufacture_year": "Four-digit year the vehicle was manufactured.",
        "engine_number": "Engine serial number.",
        "accident_date": "Date of the accident, as printed (DD/MM/YYYY).",
        "accident_place": "Place where the accident occurred.",
        "nature_of_loss": "Short description of what happened, e.g. 'Theft of accessories'.",
        "estimated_loss": "Assessor's estimated loss, with its currency prefix.",
        "claim_amount": "Amount the claimant is asking for, with its currency prefix.",
        "survey_status": "Status of the survey, e.g. 'Pending Survey'.",
        "surveyor_name": "Full name of the surveyor.",
        "declaration_place": "Place written in the declaration at the foot of the form.",
        "declaration_date": "Date written in the declaration at the foot of the form.",
        "declaration_signatory": "Name signing the declaration. May differ from the insured.",
    },
    "invoice": {
        "invoice_number": "Invoice reference, e.g. INV/2025/88035.",
        "invoice_date": "Date the invoice was raised, as printed (DD/MM/YYYY).",
        "gstin": "15-character GST identification number of the workshop.",
        "workshop_address": "Street address of the workshop, without the city.",
        "workshop_city": "City of the workshop.",
        "customer_name": "Full name of the customer.",
        "contact_number": "Phone number of the customer, including any +91 prefix.",
        "policy_number": "Insurance policy number quoted on the invoice.",
        "claim_number": "Claim reference quoted on the invoice.",
        "insurer_name": "Name of the insurance company, not the workshop.",
        "vehicle_registration": "Vehicle registration plate, e.g. MH 07 DN 3514.",
        "vehicle_make_model": "Make and model together, as one string.",
        "odometer_km": "Odometer reading, including its unit.",
        "labour_charges": "Labour charge line total, with its currency prefix.",
        "parts_cost": "Spare parts line total, with its currency prefix.",
        "subtotal": "Sum before tax, with its currency prefix.",
        "cgst": "Central GST amount, with its currency prefix.",
        "sgst": "State GST amount, with its currency prefix.",
        "total_amount": "Final amount payable, with its currency prefix.",
        "payment_mode": "How the invoice is settled, e.g. 'Cashless Settlement'.",
        "authorised_by": "Name of the person authorising the invoice.",
        "warranty_months": "Parts warranty period, including its unit.",
        "delivery_date": "Date the vehicle is delivered, as printed (DD/MM/YYYY).",
        "service_advisor": "Name of the service advisor.",
    },
    "repair_estimate": {
        "estimate_number": "Estimate reference, e.g. EST/2026/18290.",
        "estimate_date": "Date the estimate was raised, as printed (DD/MM/YYYY).",
        "validity_days": "How long the estimate stays valid, including its unit.",
        "workshop_city": "City of the workshop that assessed the vehicle.",
        "customer_name": "Full name of the customer.",
        "policy_number": "Insurance policy number quoted on the estimate.",
        "claim_number": "Claim reference quoted on the estimate.",
        "insurer_name": "Name of the insurance company, not the workshop.",
        "vehicle_registration": "Vehicle registration plate, e.g. MH 02 CG 4811.",
        "vehicle_make_model": "Make and model together, as one string.",
        "odometer_km": "Odometer reading, including its unit.",
        "nature_of_loss": "Short description of the damage assessed.",
        "panels_affected": "Count of body panels affected, as a number.",
        "labour_estimate": "Estimated labour charge, with its currency prefix.",
        "parts_estimate": "Estimated parts cost, with its currency prefix.",
        "total_estimate": "Total estimated cost, with its currency prefix.",
        "assessor_name": "Full name of the person who assessed the damage.",
        "assessment_status": "Status of the assessment, e.g. 'Surveyed - Approved'.",
    },
    "pan_card": {
        "account_number": "Ten-character taxpayer account number, e.g. XWYUS6928P.",
        "record_type": "Category of taxpayer, e.g. 'Individual'.",
        "issue_date": "Date the record was issued, as printed (DD/MM/YYYY).",
        "record_status": "Status of the record, e.g. 'Active'.",
        "holder_name": "Name of the record holder, printed in capitals.",
        "guardian_name": "Parent or guardian of the holder, printed in capitals.",
        "date_of_birth": "Holder's date of birth, as printed (DD/MM/YYYY).",
        "issuing_office": "Name of the office that issued the record.",
        "verification_reference": "Verification reference, e.g. VR4218673856.",
    },
    "driving_licence": {
        "licence_number": "Licence number, e.g. TS-08-2018-5229303.",
        "issue_date": "Date the licence was issued, as printed (DD/MM/YYYY).",
        "valid_till": "Date the licence expires, as printed (DD/MM/YYYY).",
        "vehicle_classes": "Vehicle classes the holder may drive, as printed.",
        "holder_name": "Name of the licence holder, printed in capitals.",
        "guardian_name": "Parent of the holder, printed in capitals.",
        "date_of_birth": "Holder's date of birth, as printed (DD/MM/YYYY).",
        "blood_group": "Blood group, e.g. O+.",
        "address_line": "Street address of the holder, without city or PIN.",
        "city": "City of the holder's address.",
        "pincode": "Six-digit postal PIN code.",
        "endorsements": "Endorsements on the licence, or 'None'.",
        "issuing_office": "Name of the licensing office that issued it.",
    },
}
"""``doc_type -> field key -> one-line description`` shown to the model.

The keys here are the contract with the generator's ``<doc_id>.json``. A
mismatch is caught by :func:`doculens.extraction.schemas.check_against_truth`
rather than left to show up as a mysterious zero in a results table.
"""


class SchemaError(ValueError):
    """Raised when a document type has no schema, or the keys have drifted."""


def field_keys(doc_type: str) -> tuple[str, ...]:
    """Return the known field keys for a document type, in printed order.

    Args:
        doc_type: ``claim_form`` or ``invoice``.

    Returns:
        The field keys.

    Raises:
        SchemaError: If the document type has no schema.
    """
    try:
        return tuple(FIELD_DESCRIPTIONS[doc_type])
    except KeyError:
        raise SchemaError(
            f"no field schema for doc_type {doc_type!r}; known: {list(FIELD_DESCRIPTIONS)}"
        ) from None


def describe_fields(doc_type: str) -> str:
    """Render the field list for a prompt, one key and description per line.

    Args:
        doc_type: The document type.

    Returns:
        A newline-separated list, stable in order so prompts stay cacheable.
    """
    return "\n".join(f"- {key}: {text}" for key, text in FIELD_DESCRIPTIONS[doc_type].items())


@cache
def strict_model(doc_type: str) -> type[BaseModel]:
    """Build (and cache) the key-constrained schema for a document type.

    Every known key becomes an optional string attribute carrying its
    description. ``extra="forbid"`` is what turns an invented key into a
    validation failure instead of a silently unmatched field.

    Args:
        doc_type: The document type.

    Returns:
        A Pydantic model class named after the document type.

    Raises:
        SchemaError: If the document type has no schema.
    """
    keys = field_keys(doc_type)
    fields: dict[str, Any] = {
        key: (
            str | None,
            Field(default=None, description=FIELD_DESCRIPTIONS[doc_type][key]),
        )
        for key in keys
    }
    name = "".join(part.capitalize() for part in doc_type.split("_")) + "Fields"
    return create_model(
        name,
        __config__=ConfigDict(extra="forbid"),
        __doc__=(
            f"Fields printed on a {doc_type.replace('_', ' ')}. "
            "null means absent or unreadable, never a guess."
        ),
        **fields,
    )


class LooseField(BaseModel):
    """One field as an unconstrained extractor reports it.

    Attributes:
        key: Whatever the model chose to call the field. Free text on purpose:
            this is the arm of the comparison that shows what happens without
            the constraint.
        value: The value read off the page, or ``None`` if absent.
    """

    model_config = ConfigDict(extra="forbid")

    key: Annotated[str, Field(description="Name of the field, in snake_case.")]
    value: Annotated[str | None, Field(default=None, description="Value as printed, or null.")]


class LooseExtraction(BaseModel):
    """The unconstrained request: a list of named fields.

    Attributes:
        fields: The fields the model decided to report.
    """

    model_config = ConfigDict(extra="forbid")

    fields: Annotated[
        list[LooseField], Field(default_factory=list, description="One entry per field found.")
    ]


def model_for(doc_type: str, schema_mode: str) -> type[BaseModel]:
    """Return the schema to request for a document type.

    Args:
        doc_type: The document type.
        schema_mode: ``strict`` or ``loose``.

    Returns:
        The model class.

    Raises:
        SchemaError: If the schema mode is unknown.
    """
    if schema_mode == "strict":
        return strict_model(doc_type)
    if schema_mode == "loose":
        return LooseExtraction
    raise SchemaError(f"unknown schema_mode {schema_mode!r}; expected 'strict' or 'loose'")


def check_against_truth(truth_keys: Mapping[str, set[str]]) -> None:
    """Fail loudly if the declared keys no longer match the generator's.

    A drifted key would show up as a field the extractor can never get right,
    which looks like an extractor problem and is not one. Cheap to check, so
    it is checked rather than trusted.

    Args:
        truth_keys: ``doc_type -> keys seen in the ground-truth JSON``.

    Raises:
        SchemaError: If any document type's keys differ from the schema's.
    """
    problems: list[str] = []
    for doc_type, seen in sorted(truth_keys.items()):
        if doc_type not in FIELD_DESCRIPTIONS:
            problems.append(f"{doc_type}: no schema declared")
            continue
        declared = set(field_keys(doc_type))
        missing, extra = sorted(seen - declared), sorted(declared - seen)
        if missing:
            problems.append(f"{doc_type}: in the data but undescribed: {missing}")
        if extra:
            problems.append(f"{doc_type}: described but not in the data: {extra}")
    if problems:
        raise SchemaError("field schema has drifted from the corpus:\n  " + "\n  ".join(problems))

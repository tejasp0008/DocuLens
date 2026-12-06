"""The rules extractor, on fixtures that pin its behaviour rather than its score.

Fixtures here are hand-written transcripts, not corpus files, so each test
names the one property it is about: a label on the same line, a label whose
value PaddleOCR detached onto the next line, a label that only its section
disambiguates. A test that asserted an aggregate accuracy would pass for the
wrong reasons the moment any of those changed.
"""

from __future__ import annotations

import pytest

from doculens.extraction.base import ExtractionRequest
from doculens.extraction.rules import (
    CONFIDENCE_NO_PATTERN,
    CONFIDENCE_PATTERN_FAILED,
    CONFIDENCE_PATTERN_OK,
    RulesExtractor,
    label_token,
    split_lines,
)
from doculens.extraction.schemas import SchemaError, field_keys

INVOICE = """PRECISION CAR CARE CENTRE
TAX INVOICE - ACCIDENT REPAIR
INVOICE DETAILS
Invoice Number: INV/2025/88035
Invoice Date: 23/11/2025
GSTIN: 02WZDOT8163T9ZN
Workshop Address: 51, Tara Chowk
City: Kottayam
CUSTOMER AND POLICY
Customer Name: Kashish Saraf
Contact Number: +91 9659979283
Policy Number: POL-KL-2025-993109
Claim Number: CLM/2025/6609140
Insurer: BHARAT GENERAL INSURANCE CO. LTD.
VEHICLE
Registration Number: MH 07 DN 3514
Make and Model: Maruti Suzuki Swift
Odometer Reading: 43304 km
CHARGES
Labour Charges: INR 20,248.89
Spare Parts Cost: INR 77,462.59
Subtotal: INR 97,711.48
CGST @ 9%: INR 8,794.03
SGST @ 9%: INR 8,794.03
Total Amount Payable: INR 1,15,299.55
Payment Mode: Cashless Settlement
Authorised By: Patrick Bhardwaj
TERMS
Parts Warranty: 24 months
Vehicle Delivery Date: 14/10/2026
Service Advisor: Keya Dube
"""

CLAIM_FORM = """BHARAT GENERAL INSURANCE CO. LTD.
MOTOR INSURANCE CLAIM FORM
POLICY AND CLAIM DETAILS
Policy Number: POL-TN-2020-772247
Claim Number: CLM/2022/9149733
Date of Intimation: 19/02/2026
Policy Type: Private Car Comprehensive
INSURED PERSON
Policyholder Name: Yash Kapoor
Contact Number: +91 9766629388
Email Address: chahalpahal@balan.com
Address: 90/83, Saini Circle
City: Sultan Pur Majra
State: Odisha
PIN Code: 026542
VEHICLE DETAILS
Registration Number: MH 02 CG 4811
Make: Toyota
Model: Etios
Year of Manufacture: 2021
Engine Number: 13561597D
LOSS DETAILS
Date of Accident: 13/02/2026
Place of Accident: Naihati, Bihar
Nature of Loss: Theft of accessories
Estimated Loss: INR 66,369.03
Amount Claimed: INR 61,074.02
Survey Status: Pending Survey
Surveyor Name: Lajita Chatterjee
DECLARATION
Place: Hapur
Date: 26/07/2026
Signature of Insured: Tripti Yadav
"""

# PaddleOCR detects the label and the value as separate text regions, so they
# land on separate lines -- and the boxes sort geometrically, so a value can
# appear *above* its own label. Both orderings are in this fixture, taken from
# a real transcript rather than imagined.
DETACHED_INVOICE = """PRECISION CAR CARE CENTRE
INVOICE DETAILS
Invoice Number:
INV/2025/88035
Invoice Date:
23/11/2025
GSTIN:
02WZDOT8163T9ZN
51, Tara Chowk
Workshop Address:.
Kottayam
City:
CUSTOMER AND POLICY
Customer Name:
Kashish Saraf
Claim Number:
CLM/2025/6609140
"""


@pytest.fixture
def extractor() -> RulesExtractor:
    """The extractor under test."""
    return RulesExtractor()


def _extract(extractor: RulesExtractor, text: str, doc_type: str):
    """Run the extractor and return its fields keyed by name."""
    return extractor.extract(
        ExtractionRequest(doc_id="fixture", doc_type=doc_type, text=text, ocr_source="fixture")
    ).by_key()


# ------------------------------------------------------------------- labels


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("PIN Code", "pincode"),
        ("PINCode", "pincode"),
        ("PIN  Code.", "pincode"),
        ("Workshop Address", "workshopaddress"),
        ("CGST @ 9%", "cgst9"),
    ],
)
def test_label_tokens_ignore_punctuation_and_spacing(printed, expected):
    """OCR damages spacing and punctuation far more often than letters."""
    assert label_token(printed) == expected


def test_a_rate_qualifier_does_not_stop_a_label_matching(extractor):
    """`CGST @ 9%` is the same field as `CGST`; the rate is decoration."""
    fields = _extract(extractor, INVOICE, "invoice")
    assert fields["cgst"].value == "INR 8,794.03"
    assert fields["sgst"].value == "INR 8,794.03"


# ------------------------------------------------------------------ sections


def test_sections_are_tracked_and_not_treated_as_fields():
    """An all-capitals banner is structure, not a label-value line."""
    rows = split_lines(CLAIM_FORM)
    banners = [row.text for row in rows if row.is_section]
    assert "DECLARATION" in banners
    assert "LOSS DETAILS" in banners
    declaration = [row.label for row in rows if row.section == "DECLARATION"]
    assert "Place" in declaration


def test_the_declaration_block_is_separated_from_the_accident_block(extractor):
    """The regression this test exists for.

    A claim form prints `Place of Accident:` and `Date of Accident:` under
    LOSS DETAILS, then bare `Place:` and `Date:` under DECLARATION. Only
    position tells them apart, and getting it wrong silently swaps two pairs
    of fields -- the kind of error that leaves accuracy looking fine.
    """
    fields = _extract(extractor, CLAIM_FORM, "claim_form")
    assert fields["accident_place"].value == "Naihati, Bihar"
    assert fields["accident_date"].value == "13/02/2026"
    assert fields["declaration_place"].value == "Hapur"
    assert fields["declaration_date"].value == "26/07/2026"


def test_a_bare_place_label_outside_the_declaration_is_not_claimed(extractor):
    """Without the section, the field stays unanswered rather than guessing."""
    text = "LOSS DETAILS\nPlace: Somewhere\n"
    fields = _extract(extractor, text, "claim_form")
    assert fields["declaration_place"].value is None


# ------------------------------------------------------- detached values


def test_a_value_on_the_following_line_is_found(extractor):
    """PaddleOCR's usual shape: label box, then value box."""
    fields = _extract(extractor, DETACHED_INVOICE, "invoice")
    assert fields["invoice_number"].value == "INV/2025/88035"
    assert fields["invoice_date"].value == "23/11/2025"
    assert fields["gstin"].value == "02WZDOT8163T9ZN"


def test_a_value_on_the_preceding_line_is_found(extractor):
    """A value box can sort above its own label, so both directions are tried."""
    fields = _extract(extractor, DETACHED_INVOICE, "invoice")
    assert fields["workshop_city"].value == "Kottayam"
    assert fields["workshop_address"].value == "51, Tara Chowk"


def test_a_detached_value_is_not_stolen_from_the_next_label(extractor):
    """Two adjacent labels must not have the second read as the first's value."""
    text = "INVOICE DETAILS\nInvoice Number:\nPayment Mode:\nCashless Settlement\n"
    fields = _extract(extractor, text, "invoice")
    assert fields["invoice_number"].value is None
    assert fields["payment_mode"].value == "Cashless Settlement"


def test_the_pattern_chooses_between_candidates_either_side(extractor):
    """Where a field has a known shape, the shape resolves the ordering.

    This is why no assumption about reading order is needed: of the lines
    either side of `Claim Number:`, only one looks like a claim number.
    """
    text = "Service Advisor:\nCLM/2025/6609140\nClaim Number:\nKeya Dube\n"
    fields = _extract(extractor, text, "invoice")
    assert fields["claim_number"].value == "CLM/2025/6609140"


# -------------------------------------------------------------- confidence


def test_a_value_matching_its_pattern_is_high_confidence(extractor):
    fields = _extract(extractor, INVOICE, "invoice")
    assert fields["invoice_number"].confidence == CONFIDENCE_PATTERN_OK


def test_a_free_text_field_gets_the_middle_confidence(extractor):
    fields = _extract(extractor, INVOICE, "invoice")
    assert fields["payment_mode"].confidence == CONFIDENCE_NO_PATTERN


def test_a_value_failing_its_pattern_is_reported_at_low_confidence(extractor):
    """Reported, never dropped: the agent workflow escalates on low confidence.

    Dropping it would present a garbled field as an absent one, and those
    need different handling.
    """
    text = "INVOICE DETAILS\nInvoice Date: not-a-date-at-all\n"
    fields = _extract(extractor, text, "invoice")
    assert fields["invoice_date"].value == "not-a-date-at-all"
    assert fields["invoice_date"].confidence == CONFIDENCE_PATTERN_FAILED


def test_a_missing_field_is_present_with_a_null_value(extractor):
    """Every known key appears, so a missing field can be escalated on."""
    fields = _extract(extractor, "INVOICE DETAILS\nGSTIN: 02WZDOT8163T9ZN\n", "invoice")
    assert set(fields) == set(field_keys("invoice"))
    assert fields["total_amount"].value is None
    assert fields["total_amount"].confidence == 0.0


# ------------------------------------------------------------ whole fixtures


def test_the_clean_invoice_fixture_is_read_completely(extractor):
    """Every one of the 24 invoice fields, on undamaged text."""
    fields = _extract(extractor, INVOICE, "invoice")
    expected = {
        "invoice_number": "INV/2025/88035",
        "invoice_date": "23/11/2025",
        "gstin": "02WZDOT8163T9ZN",
        "workshop_address": "51, Tara Chowk",
        "workshop_city": "Kottayam",
        "customer_name": "Kashish Saraf",
        "contact_number": "+91 9659979283",
        "policy_number": "POL-KL-2025-993109",
        "claim_number": "CLM/2025/6609140",
        "insurer_name": "BHARAT GENERAL INSURANCE CO. LTD.",
        "vehicle_registration": "MH 07 DN 3514",
        "vehicle_make_model": "Maruti Suzuki Swift",
        "odometer_km": "43304 km",
        "labour_charges": "INR 20,248.89",
        "parts_cost": "INR 77,462.59",
        "subtotal": "INR 97,711.48",
        "cgst": "INR 8,794.03",
        "sgst": "INR 8,794.03",
        "total_amount": "INR 1,15,299.55",
        "payment_mode": "Cashless Settlement",
        "authorised_by": "Patrick Bhardwaj",
        "warranty_months": "24 months",
        "delivery_date": "14/10/2026",
        "service_advisor": "Keya Dube",
    }
    assert {key: fields[key].value for key in expected} == expected


def test_the_clean_claim_form_fixture_is_read_completely(extractor):
    """Every one of the 26 claim-form fields, on undamaged text."""
    fields = _extract(extractor, CLAIM_FORM, "claim_form")
    expected = {
        "policy_number": "POL-TN-2020-772247",
        "claim_number": "CLM/2022/9149733",
        "claim_date": "19/02/2026",
        "policy_type": "Private Car Comprehensive",
        "insured_name": "Yash Kapoor",
        "contact_number": "+91 9766629388",
        "email": "chahalpahal@balan.com",
        "address_line": "90/83, Saini Circle",
        "city": "Sultan Pur Majra",
        "state": "Odisha",
        "pincode": "026542",
        "vehicle_registration": "MH 02 CG 4811",
        "vehicle_make": "Toyota",
        "vehicle_model": "Etios",
        "manufacture_year": "2021",
        "engine_number": "13561597D",
        "accident_date": "13/02/2026",
        "accident_place": "Naihati, Bihar",
        "nature_of_loss": "Theft of accessories",
        "estimated_loss": "INR 66,369.03",
        "claim_amount": "INR 61,074.02",
        "survey_status": "Pending Survey",
        "surveyor_name": "Lajita Chatterjee",
        "declaration_place": "Hapur",
        "declaration_date": "26/07/2026",
        "declaration_signatory": "Tripti Yadav",
    }
    assert {key: fields[key].value for key in expected} == expected


# --------------------------------------------------------------- grounding


def test_every_rules_value_is_grounded_by_construction(extractor):
    """A rules extractor can only copy text, so it cannot hallucinate.

    Asserted rather than assumed: it is what makes the 0.0 hallucination rate
    in the results a statement about the design and not a lucky run.
    """
    fields = _extract(extractor, INVOICE, "invoice")
    answered = [f for f in fields.values() if f.value is not None]
    assert answered
    assert all(f.grounded for f in answered)
    assert not any(f.hallucinated for f in answered)


def test_an_unknown_document_type_is_refused(extractor):
    """Better than silently returning nothing for a type with no rules."""
    with pytest.raises(SchemaError, match="no extraction rules"):
        _extract(extractor, INVOICE, "mortgage_deed")


# ----------------------------------------------- the three bundle-only layouts

PAN_CARD = """BHARAT TAXPAYER IDENTITY AUTHORITY (FICTIONAL)
TAXPAYER IDENTITY RECORD
SPECIMEN - SYNTHETIC RECORD, NOT A VALID IDENTITY DOCUMENT
ACCOUNT DETAILS
Account Number: XWYUS6928P
Record Type: Individual
Date of Issue: 17/11/2024
Record Status: Active
HOLDER DETAILS
Name: DIYA SARAF
Parent or Guardian Name: VASATIKA BARIA
Date of Birth: 14/11/1960
Issuing Office: Giridih Regional Office
VERIFICATION
Verification Reference: VR4218673856
"""

DRIVING_LICENCE = """REGIONAL TRANSPORT AUTHORITY (FICTIONAL) - TS
DRIVING LICENCE RECORD
SPECIMEN - SYNTHETIC RECORD, NOT A VALID IDENTITY DOCUMENT
LICENCE DETAILS
Licence Number: TS-08-2018-5229303
Date of Issue: 22/08/2018
Valid Till: 04/11/2030
Classes of Vehicle: LMV, TRANS
HOLDER DETAILS
Name: YASH KULKARNI
Son or Daughter of: VIVAAN GOLLA
Date of Birth: 20/01/1957
Blood Group: O+
Address: 07, Pant Chowk
City: Sambalpur
PIN Code: 833994
ENDORSEMENTS
Endorsements: None
Issuing Office: North Dumdum Licensing Office
"""


def test_the_pan_card_fixture_is_read_completely(extractor):
    """All nine fields, including the bare `Name:` label."""
    fields = _extract(extractor, PAN_CARD, "pan_card")
    expected = {
        "account_number": "XWYUS6928P",
        "record_type": "Individual",
        "issue_date": "17/11/2024",
        "record_status": "Active",
        "holder_name": "DIYA SARAF",
        "guardian_name": "VASATIKA BARIA",
        "date_of_birth": "14/11/1960",
        "issuing_office": "Giridih Regional Office",
        "verification_reference": "VR4218673856",
    }
    assert {key: fields[key].value for key in expected} == expected


def test_the_driving_licence_fixture_is_read_completely(extractor):
    """All thirteen fields, including two different dates and a bare `Name:`."""
    fields = _extract(extractor, DRIVING_LICENCE, "driving_licence")
    expected = {
        "licence_number": "TS-08-2018-5229303",
        "issue_date": "22/08/2018",
        "valid_till": "04/11/2030",
        "vehicle_classes": "LMV, TRANS",
        "holder_name": "YASH KULKARNI",
        "guardian_name": "VIVAAN GOLLA",
        "date_of_birth": "20/01/1957",
        "blood_group": "O+",
        "address_line": "07, Pant Chowk",
        "city": "Sambalpur",
        "pincode": "833994",
        "endorsements": "None",
        "issuing_office": "North Dumdum Licensing Office",
    }
    assert {key: fields[key].value for key in expected} == expected


def test_a_bare_name_label_is_not_confused_with_the_guardian(extractor):
    """`Name:` and `Parent or Guardian Name:` both end in "Name".

    Matching on a suffix, or on containment, would make these one field. The
    label token is compared whole, which is why they stay distinct.
    """
    fields = _extract(extractor, PAN_CARD, "pan_card")
    assert fields["holder_name"].value == "DIYA SARAF"
    assert fields["guardian_name"].value == "VASATIKA BARIA"


def test_two_dates_on_one_licence_are_not_swapped(extractor):
    """`Date of Issue` and `Valid Till` both match the date pattern."""
    fields = _extract(extractor, DRIVING_LICENCE, "driving_licence")
    assert fields["issue_date"].value == "22/08/2018"
    assert fields["valid_till"].value == "04/11/2030"
    assert fields["date_of_birth"].value == "20/01/1957"


def test_the_specimen_banner_is_never_reported_as_a_field(extractor):
    """It is in the transcript on purpose; it must not become a value."""
    for text, doc_type in ((PAN_CARD, "pan_card"), (DRIVING_LICENCE, "driving_licence")):
        fields = _extract(extractor, text, doc_type)
        values = [f.value for f in fields.values() if f.value]
        assert not any("SPECIMEN" in value for value in values)


def test_the_repair_estimate_fixture_is_read_completely(extractor):
    """`repair_estimate` has no documents on disk, so its rules are pinned here.

    The layout exists in the generator and appears in the classifier corpus,
    which stores images and no field supervision. Without this test its rules
    would be entirely unexercised.
    """
    text = """PRECISION CAR CARE CENTRE
REPAIR ESTIMATE - MOTOR CLAIM
ESTIMATE DETAILS
Estimate Number: EST/2026/18290
Estimate Date: 01/07/2026
Estimate Valid For: 30 days
Workshop City: Panipat
CUSTOMER AND POLICY
Customer Name: Udant Dewan
Policy Number: POL-KA-2024-776647
Claim Number: CLM/2022/9906821
Insurer: SANGAM GENERAL ASSURANCE LTD.
VEHICLE
Registration Number: MH 02 CG 4811
Make and Model: Toyota Etios
Odometer Reading: 159015 km
ASSESSED DAMAGE
Nature of Loss: Front bumper and headlamp damage
Panels Affected: 5
Estimated Labour: INR 8,496.03
Estimated Parts: INR 1,45,994.31
Total Estimated Cost: INR 1,54,490.34
ASSESSMENT
Assessed By: Gagan Sami
Assessment Status: Surveyed - Approved
"""
    fields = _extract(extractor, text, "repair_estimate")
    expected = {
        "estimate_number": "EST/2026/18290",
        "estimate_date": "01/07/2026",
        "validity_days": "30 days",
        "workshop_city": "Panipat",
        "customer_name": "Udant Dewan",
        "policy_number": "POL-KA-2024-776647",
        "claim_number": "CLM/2022/9906821",
        "insurer_name": "SANGAM GENERAL ASSURANCE LTD.",
        "vehicle_registration": "MH 02 CG 4811",
        "vehicle_make_model": "Toyota Etios",
        "odometer_km": "159015 km",
        "nature_of_loss": "Front bumper and headlamp damage",
        "panels_affected": "5",
        "labour_estimate": "INR 8,496.03",
        "parts_estimate": "INR 1,45,994.31",
        "total_estimate": "INR 1,54,490.34",
        "assessor_name": "Gagan Sami",
        "assessment_status": "Surveyed - Approved",
    }
    assert {key: fields[key].value for key in expected} == expected

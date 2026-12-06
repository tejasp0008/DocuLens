"""The decision engine, on hand-made bundles.

These bundles are written by hand rather than generated, so a bug in the
generator cannot hide a bug in the rules. Each rule gets a case that must fire
and, where the rule has an edge, a near miss that must not.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from doculens.rules.checks import normalise_name, parse_doc_date, parse_inr
from doculens.rules.engine import RuleConfigError, RuleEngine, load_rules
from doculens.rules.models import (
    ClaimBundle,
    Decision,
    DocumentKind,
    DocumentRecord,
    PolicyRecord,
)

START = date(2025, 1, 1)
END = date(2025, 12, 31)
ACCIDENT = date(2025, 6, 10)
SUBMITTED = date(2025, 6, 20)
HOLDER = "Diya Saraf"
CLAIM_NUMBER = "CLM/2025/0001234"


def _fmt(value: date) -> str:
    return value.strftime("%d/%m/%Y")


def _claim_form(name: str = HOLDER, accident: date = ACCIDENT, amount: str = "INR 80,000.00"):
    return DocumentRecord(
        doc_id="d1",
        kind=DocumentKind.CLAIM_FORM,
        fields={
            "policy_number": "POL-MH-2025-000001",
            "claim_number": CLAIM_NUMBER,
            "insured_name": name,
            "accident_date": _fmt(accident),
            "claim_amount": amount,
        },
    )


def _invoice(
    name: str = HOLDER,
    invoice_date: date = date(2025, 6, 14),
    amount: str = "INR 90,000.00",
    readable: bool = True,
):
    return DocumentRecord(
        doc_id="d2",
        kind=DocumentKind.INVOICE,
        fields={
            "policy_number": "POL-MH-2025-000001",
            "claim_number": CLAIM_NUMBER,
            "customer_name": name,
            "invoice_date": _fmt(invoice_date),
            "total_amount": amount,
        },
        readable=readable,
    )


def _bundle(documents, *, start=START, end=END, sum_insured=500_000.0, claim_number=CLAIM_NUMBER):
    return ClaimBundle(
        bundle_id="bundle_hand",
        claim_number=claim_number,
        policy=PolicyRecord(
            policy_number="POL-MH-2025-000001",
            holder_name=HOLDER,
            start_date=start,
            end_date=end,
            sum_insured_inr=sum_insured,
        ),
        documents=tuple(documents),
        submitted_on=SUBMITTED,
    )


@pytest.fixture
def engine(default_config_path):
    del default_config_path
    return RuleEngine.from_path("configs/rules.yaml")


# ----------------------------------------------------------------- firing


def test_a_complete_consistent_claim_is_accepted(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice()]))
    assert verdict.decision is Decision.ACCEPT
    assert verdict.rule_ids == ()
    assert verdict.hits == ()


def test_missing_required_document_escalates(engine):
    verdict = engine.evaluate(_bundle([_claim_form()]))
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("POL-021",)


def test_expired_policy_is_rejected(engine):
    verdict = engine.evaluate(
        _bundle([_claim_form(), _invoice()], start=date(2024, 1, 1), end=date(2024, 12, 31))
    )
    assert verdict.decision is Decision.REJECT
    assert "POL-008" in verdict.cited_rule_ids


def test_amount_above_limit_is_rejected(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice()], sum_insured=50_000.0))
    assert verdict.decision is Decision.REJECT
    assert verdict.cited_rule_ids == ("POL-017",)


def test_name_mismatch_escalates(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice(name="Pranav Kulkarni")]))
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("KYC-004",)


def test_invoice_dated_before_cover_began_is_rejected(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice(invoice_date=date(2024, 11, 2))]))
    assert verdict.decision is Decision.REJECT
    assert "POL-011" in verdict.cited_rule_ids


def test_duplicate_claim_number_escalates(engine):
    verdict = engine.evaluate(
        _bundle([_claim_form(), _invoice()]), seen_claim_numbers=[CLAIM_NUMBER]
    )
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("POL-029",)


def test_unreadable_document_escalates(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice(readable=False)]))
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("KYC-012",)


def test_low_ocr_confidence_counts_as_unreadable(engine):
    faint = _invoice().model_copy(update={"ocr_confidence": 20.0})
    verdict = engine.evaluate(_bundle([_claim_form(), faint]))
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("KYC-012",)


# ------------------------------------------------------------- near misses


def test_amount_exactly_at_the_limit_does_not_fire(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice()], sum_insured=90_000.0))
    assert verdict.decision is Decision.ACCEPT


def test_loss_on_the_last_day_of_cover_does_not_fire(engine):
    verdict = engine.evaluate(_bundle([_claim_form(accident=END), _invoice()], end=END))
    assert verdict.decision is Decision.ACCEPT


def test_invoice_dated_on_the_first_day_of_cover_does_not_fire(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice(invoice_date=START)]))
    assert verdict.decision is Decision.ACCEPT


def test_reordered_name_with_an_honorific_does_not_fire(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice(name="Shri SARAF, Diya")]))
    assert verdict.decision is Decision.ACCEPT


def test_high_ocr_confidence_does_not_fire(engine):
    crisp = _invoice().model_copy(update={"ocr_confidence": 94.0})
    verdict = engine.evaluate(_bundle([_claim_form(), crisp]))
    assert verdict.decision is Decision.ACCEPT


# -------------------------------------------------------------- precedence


def test_escalate_outranks_reject(engine):
    # Expired policy (REJECT) and an unreadable page (ESCALATE) together: the
    # bundle has not been shown to be rejectable either, so a human decides.
    verdict = engine.evaluate(
        _bundle(
            [_claim_form(), _invoice(readable=False)],
            start=date(2024, 1, 1),
            end=date(2024, 12, 31),
        )
    )
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("KYC-012",)
    # The rejection is still recorded, so an auditor sees the whole picture.
    assert "POL-008" in {hit.rule_id for hit in verdict.hits}


def test_expired_plus_name_mismatch_escalates_citing_only_the_mismatch(engine):
    """POL-008 asks to reject, KYC-004 asks to escalate: escalation wins.

    The claimant may not be the person entitled to claim at all, so rejecting
    on the expiry would be deciding the wrong question.
    """
    verdict = engine.evaluate(
        _bundle(
            [_claim_form(), _invoice(name="Pranav Kulkarni")],
            start=date(2024, 1, 1),
            end=date(2024, 12, 31),
        )
    )
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("KYC-004",)
    assert verdict.all_rule_ids == ("KYC-004", "POL-008")


def test_above_limit_plus_duplicate_escalates_citing_only_the_duplicate(engine):
    """POL-017 asks to reject, POL-029 asks to escalate: escalation wins."""
    verdict = engine.evaluate(
        _bundle([_claim_form(), _invoice()], sum_insured=50_000.0),
        seen_claim_numbers=[CLAIM_NUMBER],
    )
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("POL-029",)
    assert verdict.all_rule_ids == ("POL-017", "POL-029")


def test_unreadable_plus_expired_escalates_citing_only_the_legibility(engine):
    """The expiry is read from the policy master, so POL-008 still fires."""
    verdict = engine.evaluate(
        _bundle(
            [_claim_form(), _invoice(readable=False)],
            start=date(2024, 1, 1),
            end=date(2024, 12, 31),
        )
    )
    assert verdict.decision is Decision.ESCALATE
    assert verdict.cited_rule_ids == ("KYC-012",)
    assert verdict.all_rule_ids == ("KYC-012", "POL-008")


def test_two_rejections_both_justify_the_rejection(engine):
    """Equal severity: every firing rule justifies the decision, so all cite."""
    verdict = engine.evaluate(
        _bundle(
            [_claim_form(), _invoice(invoice_date=date(2023, 5, 1))],
            start=date(2024, 1, 1),
            end=date(2024, 12, 31),
        )
    )
    assert verdict.decision is Decision.REJECT
    assert verdict.cited_rule_ids == ("POL-008", "POL-011")
    assert verdict.all_rule_ids == ("POL-008", "POL-011")


def test_all_rule_ids_is_never_narrower_than_the_citation(engine):
    bundles = [
        _bundle([_claim_form(), _invoice()], sum_insured=50_000.0),
        _bundle(
            [_claim_form(), _invoice(readable=False)],
            end=date(2024, 12, 31),
            start=date(2024, 1, 1),
        ),
        _bundle([_claim_form()]),
    ]
    for bundle in bundles:
        verdict = engine.evaluate(bundle)
        assert set(verdict.cited_rule_ids) <= set(verdict.all_rule_ids)


def test_precedence_is_what_the_config_declares(engine):
    assert [d.value for d in engine.rules.precedence] == ["ESCALATE", "REJECT", "ACCEPT"]


def test_every_hit_carries_evidence(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice()], sum_insured=50_000.0))
    assert verdict.hits
    for hit in verdict.hits:
        assert hit.evidence
        assert all(item.field for item in hit.evidence)


def test_verdict_is_labelled_with_the_engine(engine):
    verdict = engine.evaluate(_bundle([_claim_form(), _invoice()]))
    assert verdict.engine == "rules:rules.yaml"


# ------------------------------------------------------------ config errors


def test_unknown_check_is_rejected(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(
        "rules:\n  - id: POL-001\n    check: no_such_check\n    outcome: REJECT\n    message: x\n",
        encoding="utf-8",
    )
    with pytest.raises(RuleConfigError, match="unknown check"):
        load_rules(path)


def test_unknown_outcome_is_rejected(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(
        "rules:\n  - id: POL-001\n    check: policy_expired\n    outcome: MAYBE\n    message: x\n",
        encoding="utf-8",
    )
    with pytest.raises(RuleConfigError, match="outcome must be one of"):
        load_rules(path)


def test_duplicate_rule_id_is_rejected(tmp_path):
    path = tmp_path / "rules.yaml"
    body = (
        "rules:\n"
        "  - id: POL-008\n    check: policy_expired\n    outcome: REJECT\n    message: x\n"
        "  - id: POL-008\n    check: policy_expired\n    outcome: REJECT\n    message: y\n"
    )
    path.write_text(body, encoding="utf-8")
    with pytest.raises(RuleConfigError, match="duplicate rule id"):
        load_rules(path)


def test_incomplete_precedence_is_rejected(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text(
        "precedence: [ESCALATE, REJECT]\n"
        "rules:\n  - id: POL-008\n    check: policy_expired\n"
        "    outcome: REJECT\n    message: x\n",
        encoding="utf-8",
    )
    with pytest.raises(RuleConfigError, match="exactly once"):
        load_rules(path)


def test_missing_rules_file_is_rejected(tmp_path):
    with pytest.raises(RuleConfigError, match="not found"):
        load_rules(tmp_path / "absent.yaml")


# ------------------------------------------------------------------ parsing


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("INR 1,15,299.55", 115299.55),
        ("INR 900.00", 900.0),
        ("1,23,456.50", 123456.50),
        ("not an amount", None),
    ],
)
def test_parse_inr(text, expected):
    assert parse_inr(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("23/11/2025", date(2025, 11, 23)), ("01/01/2020", date(2020, 1, 1)), ("31/02/2020", None)],
)
def test_parse_doc_date(text, expected):
    assert parse_doc_date(text) == expected


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("Diya Saraf", "SARAF DIYA"),
        ("Dr. Diya Saraf", "diya saraf"),
        ("Shri Saraf, Diya", "Diya Saraf"),
    ],
)
def test_names_that_should_compare_equal(left, right):
    assert normalise_name(left) == normalise_name(right)


@pytest.mark.parametrize(
    ("left", "right"),
    [("Diya Saraf", "Diya Nair"), ("Pranav Kulkarni", "Diya Saraf")],
)
def test_names_that_should_differ(left, right):
    assert normalise_name(left) != normalise_name(right)


def test_a_policy_cannot_end_before_it_starts():
    with pytest.raises(ValueError, match="precedes start_date"):
        PolicyRecord(
            policy_number="POL-1",
            holder_name=HOLDER,
            start_date=START,
            end_date=START - timedelta(days=1),
            sum_insured_inr=1000.0,
        )

"""The extraction metrics, the sampler, and the strict-JSON schema transform.

The metric tests build their long-format rows by hand. That is deliberate: a
precision computed from a real extractor's output tests the extractor and the
metric at once, and when it moves you cannot tell which one changed.
"""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from doculens.eval.extraction_eval import (
    LONG_COLUMNS,
    _rates,
    normalise_value,
    sample_transcripts,
    score_result,
    summarise,
)
from doculens.extraction.base import (
    ExtractedField,
    ExtractionResult,
    TextSpan,
    find_span,
)
from doculens.extraction.schemas import LooseExtraction, strict_model
from doculens.llm.schema_tools import strict_schema

TRANSCRIPT = "Invoice Number: INV/2025/88035\nTotal Amount Payable: INR 1,15,299.55\n"


def _row(**overrides) -> dict:
    """One long-format row with sensible defaults."""
    row = dict.fromkeys(LONG_COLUMNS)
    row.update(
        {
            "doc_id": "doc_002",
            "doc_type": "invoice",
            "split": "test",
            "degradation": "none",
            "level": 0,
            "ocr_source": "tesseract_raw",
            "extractor": "rules",
            "model": None,
            "schema_mode": None,
            "answered": True,
            "exact": True,
            "normalised": True,
            "grounded": True,
            "hallucinated": False,
            "confidence": 0.9,
        }
    )
    row.update(overrides)
    return row


def _frame(rows: list[dict]) -> pd.DataFrame:
    """A long-format frame from hand-built rows."""
    return pd.DataFrame(rows, columns=list(LONG_COLUMNS))


# ------------------------------------------------------------------- rates


def test_precision_and_recall_use_the_denominators_the_docstring_claims():
    """Ten fields, six answered, four of those right."""
    rows = [_row(exact=i < 4, normalised=i < 4) for i in range(6)]
    rows += [_row(answered=False, exact=False, normalised=False, grounded=False) for _ in range(4)]
    rates = _rates(_frame(rows))
    assert rates["n_fields"] == 10
    assert rates["n_answered"] == 6
    assert rates["precision"] == pytest.approx(4 / 6)
    assert rates["recall"] == pytest.approx(4 / 10)
    assert rates["answer_rate"] == pytest.approx(0.6)


def test_an_extractor_that_answers_nothing_scores_zero_precision():
    """Not 1.0.

    Precision over an empty set is conventionally undefined, and the tempting
    choice -- 1.0, "it was never wrong" -- would rank a silent extractor as
    perfect. Zero is the honest reading of "it never got anything right".
    """
    rows = [_row(answered=False, exact=False, normalised=False, grounded=False) for _ in range(5)]
    rates = _rates(_frame(rows))
    assert rates["precision"] == 0.0
    assert rates["recall"] == 0.0
    assert rates["f1"] == 0.0


def test_f1_punishes_buying_precision_by_declining_to_answer():
    """The reason F1 is the headline and precision alone is not."""
    confident = _frame([_row()] + [_row(answered=False, exact=False) for _ in range(9)])
    thorough = _frame([_row() for _ in range(7)] + [_row(exact=False) for _ in range(3)])
    assert _rates(confident)["precision"] > _rates(thorough)["precision"]
    assert _rates(confident)["f1"] < _rates(thorough)["f1"]


def test_hallucination_rate_is_measured_against_answers_not_all_fields():
    """Four answered, one ungrounded, six unanswered: the rate is 1/4."""
    rows = [_row() for _ in range(3)]
    rows.append(_row(exact=False, normalised=False, grounded=False, hallucinated=True))
    rows += [_row(answered=False, exact=False, normalised=False, grounded=False) for _ in range(6)]
    rates = _rates(_frame(rows))
    assert rates["n_answered"] == 4
    assert rates["hallucination_rate"] == pytest.approx(0.25)


def test_a_wrong_but_grounded_value_is_not_counted_as_hallucinated():
    """Misread and invented are different failures with different fixes."""
    rates = _rates(_frame([_row(exact=False, normalised=False, grounded=True, hallucinated=False)]))
    assert rates["hallucination_rate"] == 0.0
    assert rates["recall"] == 0.0


def test_summarise_keeps_a_group_whose_every_field_failed():
    """A method with no successes must appear, not vanish from the table."""
    rows = [_row(ocr_source="good")] + [
        _row(ocr_source="bad", answered=False, exact=False, normalised=False, grounded=False)
    ]
    table = summarise(_frame(rows), ["ocr_source"])
    assert set(table["ocr_source"]) == {"good", "bad"}
    assert float(table.loc[table.ocr_source == "bad", "recall"].iloc[0]) == 0.0


# --------------------------------------------------------------- normalising


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        ("INR 1,15,299.55", "inr  1,15,299.55", True),
        ("INR 1,15,299.55", "INR 1,15,299 55", False),
        ("Kottayam", "kottayam", True),
        ("20,248.89", "20,24889", False),
    ],
)
def test_normalisation_forgives_spacing_and_case_but_not_digits(left, right, equal):
    """A lost decimal point must never normalise into a match."""
    assert (normalise_value(left) == normalise_value(right)) is equal


# -------------------------------------------------------------- score_result


def test_an_invented_key_is_scored_as_answered_and_wrong():
    """Otherwise a loose extractor could raise precision by making keys up."""
    result = ExtractionResult(
        doc_id="doc_002",
        doc_type="invoice",
        extractor="llm",
        ocr_source="tesseract_raw",
        schema_mode="loose",
        fields=(ExtractedField(key="total_payable", value="INR 1.00", confidence=0.8),),
    )
    rows = score_result(result, {"total_amount": "INR 1,15,299.55"}, {})
    frame = _frame(rows)
    invented = frame[frame.field_key == "total_payable"]
    assert len(invented) == 1
    assert bool(invented.answered.iloc[0]) is True
    assert bool(invented.exact.iloc[0]) is False


def test_every_schema_key_is_scored_even_when_absent_from_the_result():
    """24 invoice fields are always in the denominator."""
    result = ExtractionResult(
        doc_id="doc_002", doc_type="invoice", extractor="rules", ocr_source="tesseract_raw"
    )
    rows = score_result(result, {"total_amount": "INR 1.00"}, {})
    assert len(rows) == len(strict_model("invoice").model_fields)
    assert all(row["answered"] is False for row in rows)


# ------------------------------------------------------------------- spans


def test_find_span_returns_offsets_into_the_original_text():
    span = find_span(TRANSCRIPT, "INR 1,15,299.55")
    assert isinstance(span, TextSpan)
    assert TRANSCRIPT[span.start : span.end] == "INR 1,15,299.55"


def test_find_span_rejects_a_value_that_is_not_there():
    assert find_span(TRANSCRIPT, "INR 9,99,999.99") is None


def test_find_span_ignores_an_empty_value():
    assert find_span(TRANSCRIPT, "   ") is None


# ------------------------------------------------------------------ sampler


@pytest.fixture
def candidates() -> pd.DataFrame:
    """A synthetic pool spanning four sources, eight conditions, two types."""
    rows = []
    for source in ("tess_raw", "tess_pipe", "paddle_raw", "paddle_pipe"):
        for degradation, level in (
            ("none", 0),
            ("blur", 1),
            ("blur", 3),
            ("skew", 1),
            ("skew", 3),
            ("noise", 2),
            ("jpeg", 2),
            ("lowlight", 3),
        ):
            for doc in range(4):
                rows.append(
                    {
                        "doc_id": f"doc_{doc:03d}",
                        "doc_type": "invoice" if doc % 2 else "claim_form",
                        "degradation": degradation,
                        "level": level,
                        "method": source,
                        "text": "x",
                        "split": "test",
                        "status": "ok",
                    }
                )
    return pd.DataFrame(rows)


def test_the_sample_is_the_requested_size(candidates):
    assert len(sample_transcripts(candidates, 16, seed=42)) == 16


def test_the_sample_is_deterministic(candidates):
    first = sample_transcripts(candidates, 16, seed=42)
    second = sample_transcripts(candidates, 16, seed=42)
    assert first.equals(second)


def test_the_sample_spreads_across_every_ocr_source(candidates):
    """The point of stratifying: a per-source table needs every source."""
    sample = sample_transcripts(candidates, 16, seed=42)
    assert set(sample["method"]) == set(candidates["method"])
    counts = sample["method"].value_counts()
    assert counts.max() - counts.min() <= 1


def test_the_sample_spreads_across_conditions_and_types(candidates):
    sample = sample_transcripts(candidates, 16, seed=42)
    assert sample.groupby(["degradation", "level"]).ngroups >= 8
    assert set(sample["doc_type"]) == {"invoice", "claim_form"}


def test_a_smaller_sample_is_a_subset_of_a_larger_one(candidates):
    """What makes the strict and loose arms paired rather than merely similar.

    The draw is incremental, so `--sample-size 10` is the first ten picks of
    the thirty. Without this the key-constraint comparison would be between
    two different sets of documents.
    """
    keys = ["doc_id", "degradation", "level", "method"]
    small = sample_transcripts(candidates, 8, seed=42)[keys].apply(tuple, axis=1)
    large = sample_transcripts(candidates, 24, seed=42)[keys].apply(tuple, axis=1)
    assert set(small) <= set(large)


def test_asking_for_everything_returns_everything(candidates):
    assert len(sample_transcripts(candidates, len(candidates) + 10, seed=42)) == len(candidates)


# ----------------------------------------------- strict JSON schema transform


def test_every_object_node_forbids_additional_properties():
    """Groq's strict mode rejects a schema without this, with an HTTP 400."""
    schema = strict_schema(strict_model("invoice").model_json_schema())
    assert schema["additionalProperties"] is False


def test_every_property_is_required_even_the_optional_ones():
    """Strict mode has no optional fields; absence is carried by `null`."""
    schema = strict_schema(strict_model("invoice").model_json_schema())
    assert set(schema["required"]) == set(schema["properties"])


def test_optionality_survives_as_a_nullable_type():
    """The reason forcing `required` does not force the model to invent."""
    schema = strict_schema(strict_model("invoice").model_json_schema())
    types = schema["properties"]["total_amount"]["anyOf"]
    assert {entry["type"] for entry in types} == {"string", "null"}


def test_nested_definitions_are_tightened_too():
    """The bug this function exists for was a missed `$defs` node."""
    schema = strict_schema(LooseExtraction.model_json_schema())
    nested = schema["$defs"]["LooseField"]
    assert nested["additionalProperties"] is False
    assert set(nested["required"]) == set(nested["properties"])


def test_the_input_schema_is_not_mutated():
    """The transform returns a copy; callers keep passing the original around."""
    original = {"type": "object", "properties": {"a": {"type": "string"}}}
    snapshot = copy.deepcopy(original)
    result = strict_schema(original)
    assert original == snapshot, "the input schema was modified in place"
    assert result is not original
    assert result["additionalProperties"] is False


def test_the_missing_required_list_is_what_the_provider_rejects():
    """The attribution, pinned, because docs/DESIGN_DECISIONS.md had it wrong.

    Every extraction field defaults to None, so pydantic emits no `required`
    at all -- and Groq's strict mode rejects precisely that, by name. The
    `additionalProperties` clause pydantic already supplies here, via
    `extra="forbid"`, so it was never the blocker.
    """
    raw = strict_model("invoice").model_json_schema()
    assert raw["additionalProperties"] is False, "pydantic supplies this one"
    assert "required" not in raw, "pydantic omits this one; the provider demands it"
    assert set(strict_schema(raw)["required"]) == set(raw["properties"])

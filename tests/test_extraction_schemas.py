"""The field schemas must match what the generator actually prints.

`check_against_truth` compares the declared keys against supervision found on
disk, which covers `claim_form`, `invoice`, `pan_card` and `driving_licence`.
It cannot cover `repair_estimate`, because that layout appears only in the
classifier corpus and that corpus stores images with no field JSON. So the
check here goes to the source instead: the generator's own layout functions,
which is where every key originates. That catches a drifted key for all five
layouts, including the one with no documents to compare against.
"""

from __future__ import annotations

import json
import random
from datetime import date

import pytest
from faker import Faker

from doculens.data.generator import _LAYOUTS, structured_fields
from doculens.extraction.rules import RULES
from doculens.extraction.schemas import (
    DOC_TYPES,
    FIELD_DESCRIPTIONS,
    SchemaError,
    check_against_truth,
    field_keys,
    strict_model,
)

REFERENCE = date(2026, 11, 10)
"""The pinned generator reference date, so a layout is reproducible here."""


def _generated_keys(doc_type: str, seed: int = 42) -> tuple[str, ...]:
    """Field keys the generator prints for one layout."""
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    lines = _LAYOUTS[doc_type](fake, random.Random(seed), REFERENCE)
    return tuple(structured_fields(lines))


@pytest.mark.parametrize("doc_type", sorted(_LAYOUTS))
def test_every_generator_layout_has_a_schema(doc_type):
    """A layout with no schema cannot be extracted from at all."""
    assert doc_type in FIELD_DESCRIPTIONS, (
        f"{doc_type} is generated but has no field schema; extraction would refuse it"
    )


@pytest.mark.parametrize("doc_type", sorted(_LAYOUTS))
def test_the_schema_keys_match_what_the_generator_prints(doc_type):
    """The drift check that works even for a layout with no documents on disk."""
    declared, generated = set(field_keys(doc_type)), set(_generated_keys(doc_type))
    assert declared == generated, (
        f"{doc_type}: described but not printed {sorted(declared - generated)}; "
        f"printed but undescribed {sorted(generated - declared)}"
    )


@pytest.mark.parametrize("doc_type", sorted(_LAYOUTS))
def test_the_schema_keys_are_in_printed_order(doc_type):
    """Order is the prompt's order, so a stable one keeps prompts cacheable."""
    assert field_keys(doc_type) == _generated_keys(doc_type)


@pytest.mark.parametrize("doc_type", DOC_TYPES)
def test_every_field_of_every_type_carries_a_description(doc_type):
    model = strict_model(doc_type)
    missing = [
        name for name, info in model.model_fields.items() if not (info.description or "").strip()
    ]
    assert not missing, f"{doc_type}: fields with no description: {missing}"


@pytest.mark.parametrize("doc_type", sorted(_LAYOUTS))
def test_every_layout_has_extraction_rules_for_every_field(doc_type):
    """A key with no rule can never be found, which looks like a weak extractor."""
    assert doc_type in RULES, f"{doc_type} has a schema but no rules"
    ruled = {rule.key for rule in RULES[doc_type]}
    assert ruled == set(field_keys(doc_type)), (
        f"{doc_type}: fields with no rule {sorted(set(field_keys(doc_type)) - ruled)}; "
        f"rules for unknown fields {sorted(ruled - set(field_keys(doc_type)))}"
    )


def test_the_drift_check_rejects_an_unknown_document_type():
    with pytest.raises(SchemaError, match="no schema declared"):
        check_against_truth({"mortgage_deed": {"a", "b"}})


def test_the_drift_check_rejects_a_key_the_schema_does_not_describe():
    keys = set(field_keys("invoice")) | {"crypto_wallet"}
    with pytest.raises(SchemaError, match="undescribed"):
        check_against_truth({"invoice": keys})


def test_the_drift_check_rejects_a_described_key_missing_from_the_data():
    keys = set(field_keys("invoice")) - {"total_amount"}
    with pytest.raises(SchemaError, match="not in the data"):
        check_against_truth({"invoice": keys})


def test_the_drift_check_passes_on_the_real_corpus(config):
    """The live check, so a regenerated corpus cannot silently diverge."""
    seen: dict[str, set[str]] = {}
    for path in sorted(config.paths.clean_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        seen.setdefault(str(record["doc_type"]), set()).update(record["fields"])
    if not seen:
        pytest.skip("no standalone corpus on disk")
    check_against_truth(seen)


def test_the_specimen_line_is_not_a_field(config):
    """It stays in the ground-truth *text*, and must never become a field.

    The identity layouts print a SPECIMEN banner so a synthetic record can
    never be mistaken for a real one. It is a title line, not a label/value
    line, so it belongs in the transcript and not in the supervision -- and
    an extractor that reported it as a field would be inventing one.
    """
    for doc_type in ("pan_card", "driving_licence"):
        keys = field_keys(doc_type)
        assert not any("specimen" in key.lower() for key in keys)
        lines = _generated_keys(doc_type)
        assert not any("specimen" in key.lower() for key in lines)

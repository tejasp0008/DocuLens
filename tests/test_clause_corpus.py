"""The policy and KYC clause corpus, and its link to the rule engine."""

from __future__ import annotations

import pytest

from doculens.rag.corpus import (
    MANIFEST_COLUMNS,
    CorpusError,
    build_manifest,
    clause_index,
    load_clauses,
    parse_clause,
)
from doculens.rules.engine import RuleEngine

MIN_CLAUSES = 40
MAX_CLAUSES = 60


@pytest.fixture(scope="module")
def clauses(config):
    return load_clauses(config.paths.corpus_dir, config.paths.root)


def test_the_corpus_is_within_the_planned_size(clauses):
    assert MIN_CLAUSES <= len(clauses) <= MAX_CLAUSES


def test_every_clause_has_an_id_title_source_and_body(clauses):
    for clause in clauses:
        assert clause.clause_id
        assert clause.title
        assert clause.source, f"{clause.clause_id} has no citable source"
        assert len(clause.text.split()) >= 20, f"{clause.clause_id} is too short to be useful"


def test_clause_ids_are_unique_and_sorted(clauses):
    ids = [clause.clause_id for clause in clauses]
    assert len(set(ids)) == len(ids)
    assert ids == sorted(ids)


def test_the_corpus_covers_every_planned_category(clauses):
    expected = {
        "coverage_limits",
        "exclusions",
        "required_documents",
        "waiting_periods",
        "document_validity",
        "kyc_identity",
        "period_of_insurance",
        "duplicate_claims",
    }
    assert expected <= {clause.category for clause in clauses}


def test_every_rule_id_resolves_to_a_clause(config):
    """The contract that makes a decision citable.

    A rule whose id has no clause behind it produces a decision that cannot be
    justified, which the safety rules forbid.
    """
    engine = RuleEngine.from_path(config.rules_path)
    index = clause_index(config.paths.corpus_dir, config.paths.root)
    unresolved = [rule_id for rule_id in engine.rules.rule_ids if rule_id not in index]
    assert unresolved == [], f"rule ids with no clause in the corpus: {unresolved}"


def test_each_rule_clause_mentions_its_subject(config):
    """A spot check that rule ids point at the *right* clause, not just any.

    Resolving is necessary but not sufficient: POL-017 resolving to a clause
    about waiting periods would still be wrong.
    """
    index = clause_index(config.paths.corpus_dir, config.paths.root)
    expected_terms = {
        "POL-021": ("document", "claim form", "invoice"),
        "POL-008": ("period of insurance", "expiry", "date of loss"),
        "POL-017": ("limit of indemnity", "exceed"),
        "KYC-004": ("name", "consistent", "identity"),
        "POL-011": ("before", "commencement", "invoice"),
        "POL-029": ("claim number", "duplicate", "register"),
        "KYC-012": ("legible", "read", "review"),
    }
    for clause_id, terms in expected_terms.items():
        haystack = f"{index[clause_id].title} {index[clause_id].text}".lower()
        assert any(term in haystack for term in terms), f"{clause_id} does not discuss {terms}"


def test_manifest_has_the_declared_schema(config):
    manifest = build_manifest(config.paths.corpus_dir, config.paths.root)
    assert tuple(manifest.columns) == MANIFEST_COLUMNS
    assert len(manifest) == len(load_clauses(config.paths.corpus_dir, config.paths.root))
    assert manifest["clause_id"].is_unique
    assert (manifest["n_words"] > 0).all()
    assert manifest["path"].str.startswith("data/corpus/").all()


def test_clause_body_excludes_the_markdown_heading(clauses):
    for clause in clauses:
        assert not clause.text.lstrip().startswith("#")


def test_front_matter_must_be_present(tmp_path):
    path = tmp_path / "POL-001.md"
    path.write_text("Just a body with no front matter.\n", encoding="utf-8")
    with pytest.raises(CorpusError, match="front matter"):
        parse_clause(path)


def test_clause_id_must_match_the_file_name(tmp_path):
    path = tmp_path / "POL-001.md"
    path.write_text(
        '---\nid: POL-002\ntitle: "T"\ncategory: c\nsource: "s"\n---\n\nBody text here.\n',
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="does not match the file name"):
        parse_clause(path)


def test_clause_id_must_follow_the_identifier_format(tmp_path):
    path = tmp_path / "POLICY-1.md"
    path.write_text(
        '---\nid: POLICY-1\ntitle: "T"\ncategory: c\nsource: "s"\n---\n\nBody text here.\n',
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="must look like"):
        parse_clause(path)


def test_empty_body_is_rejected(tmp_path):
    path = tmp_path / "POL-001.md"
    path.write_text(
        '---\nid: POL-001\ntitle: "T"\ncategory: c\nsource: "s"\n---\n\n# POL-001 — T\n',
        encoding="utf-8",
    )
    with pytest.raises(CorpusError, match="body is empty"):
        parse_clause(path)


def test_missing_directory_is_rejected(tmp_path):
    with pytest.raises(CorpusError, match="not found"):
        load_clauses(tmp_path / "absent")

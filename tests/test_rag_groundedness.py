"""The groundedness check must catch a fabricated rule id and a fabricated quote.

Those two are the point of this module, so they are tested against the real
corpus rather than against a toy one: a check that passes on three invented
clauses says nothing about whether it would pass on 52 real ones with
overlapping legal boilerplate.
"""

from __future__ import annotations

import pytest

from doculens.rag.corpus import load_clauses
from doculens.rag.groundedness import (
    MIN_QUOTE_CHARS,
    Citation,
    check_citations,
    extract_citations,
    normalise_quote,
)


@pytest.fixture(scope="module")
def corpus(request) -> dict[str, str]:
    """``clause_id -> text`` for the real corpus."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    clauses = load_clauses(root / "data" / "corpus", root)
    if not clauses:
        pytest.skip("no clause corpus on disk")
    return {clause.clause_id: clause.text for clause in clauses}


# ------------------------------------------------------- a fabricated rule id


def test_a_rule_id_that_does_not_exist_is_caught(corpus):
    """`POL-099` is not in the corpus at all."""
    report = check_citations([Citation(clause_id="POL-099")], ["POL-017"], corpus)
    assert not report.grounded
    assert report.score == 0.0
    assert [v.kind for v in report.violations] == ["unknown_rule"]


def test_a_real_rule_that_was_never_retrieved_is_caught(corpus):
    """The subtler failure, and the reason the check is against the retrieved set.

    POL-039 is a real clause. If the justification cites it but the retriever
    never returned it, the model did not read it — it guessed, and happened to
    guess a real identifier. Accepting that would hide a retrieval failure
    behind a plausible answer.
    """
    report = check_citations([Citation(clause_id="POL-039")], ["POL-017", "POL-018"], corpus)
    assert not report.grounded
    assert [v.kind for v in report.violations] == ["unretrieved_rule"]
    assert "was not retrieved" in report.violations[0].detail


def test_the_two_failures_are_reported_as_different_kinds(corpus):
    """They need different fixes: a model problem and a retrieval problem."""
    report = check_citations(
        [Citation(clause_id="POL-099"), Citation(clause_id="POL-039")],
        ["POL-017"],
        corpus,
    )
    assert {v.kind for v in report.violations} == {"unknown_rule", "unretrieved_rule"}


# --------------------------------------------------------- a fabricated quote


def test_a_quote_that_is_not_in_the_cited_clause_is_caught(corpus):
    """Real rule, retrieved, and the quotation is invented."""
    report = check_citations(
        [
            Citation(
                clause_id="POL-017",
                quote="the Insurer shall pay twice the limit of indemnity in all cases",
            )
        ],
        ["POL-017"],
        corpus,
    )
    assert not report.grounded
    assert [v.kind for v in report.violations] == ["quote_not_found"]


def test_a_paraphrase_is_not_accepted_as_a_quote(corpus):
    """The whole value of a quote is that it is verbatim.

    A check loose enough to accept a paraphrase would accept a sentence that
    says the opposite of the clause, because the words would mostly overlap.
    """
    report = check_citations(
        [Citation(clause_id="POL-001", quote="cover begins the day the premium is paid")],
        ["POL-001"],
        corpus,
    )
    assert not report.grounded
    assert report.violations[0].kind == "quote_not_found"


def test_a_quote_lifted_from_a_different_clause_is_caught(corpus):
    """Attributing a real sentence to the wrong rule is still fabrication."""
    stolen = corpus["POL-039"][:60]
    report = check_citations(
        [Citation(clause_id="POL-035", quote=stolen)], ["POL-035", "POL-039"], corpus
    )
    assert not report.grounded
    assert report.violations[0].kind == "quote_not_found"


def test_a_verbatim_quote_from_the_retrieved_clause_passes(corpus):
    report = check_citations(
        [Citation(clause_id="POL-017", quote=corpus["POL-017"][:70])], ["POL-017"], corpus
    )
    assert report.grounded
    assert report.score == 1.0
    assert report.violations == ()


def test_whitespace_and_case_differences_are_forgiven(corpus):
    """A model reflowing a quote across lines has not fabricated anything."""
    original = corpus["POL-018"][:80]
    mangled = "  ".join(original.upper().split())
    report = check_citations([Citation(clause_id="POL-018", quote=mangled)], ["POL-018"], corpus)
    assert report.grounded


def test_a_quote_too_short_to_identify_a_source_is_refused(corpus):
    """The word `shall` appears throughout the corpus and proves nothing."""
    report = check_citations([Citation(clause_id="POL-017", quote="shall")], ["POL-017"], corpus)
    assert not report.grounded
    assert report.violations[0].kind == "quote_too_short"
    assert str(MIN_QUOTE_CHARS) in report.violations[0].detail


def test_a_citation_with_no_quote_is_judged_on_its_rule_id_alone(corpus):
    """Structured output may legitimately cite without quoting."""
    report = check_citations([Citation(clause_id="POL-017")], ["POL-017"], corpus)
    assert report.grounded


# ------------------------------------------------------------------- scoring


def test_the_score_is_the_share_of_grounded_citations(corpus):
    report = check_citations(
        [
            Citation(clause_id="POL-017"),
            Citation(clause_id="POL-018"),
            Citation(clause_id="POL-099"),
            Citation(clause_id="POL-020"),
        ],
        ["POL-017", "POL-018", "POL-020"],
        corpus,
    )
    assert report.n_citations == 4
    assert report.n_grounded == 3
    assert report.score == pytest.approx(0.75)


def test_citing_nothing_scores_zero_not_one(corpus):
    """The convention that matters.

    Scoring an uncited answer 1.0 — "none of its citations were wrong" —
    would rank a justification with no evidence as perfectly grounded, which
    is the opposite of the truth.
    """
    report = check_citations([], ["POL-017"], corpus)
    assert report.score == 0.0
    assert report.grounded is False


def test_every_violation_is_reported_not_just_the_first(corpus):
    """A report that stopped at the first failure would hide the rest."""
    report = check_citations(
        [Citation(clause_id="POL-098"), Citation(clause_id="POL-099")], ["POL-017"], corpus
    )
    assert len(report.violations) == 2


def test_one_citation_can_raise_two_violations(corpus):
    """An unretrieved rule *and* a bad quote are both worth saying."""
    report = check_citations(
        [Citation(clause_id="POL-039", quote="this sentence is nowhere in the corpus at all")],
        ["POL-017"],
        corpus,
    )
    kinds = {v.kind for v in report.violations}
    assert "unretrieved_rule" in kinds


# -------------------------------------------------------------- free-text ids


def test_rule_ids_are_pulled_out_of_free_text():
    found = extract_citations("Declined under POL-037 and POL-039; see also KYC-010.")
    assert [c.clause_id for c in found] == ["POL-037", "POL-039", "KYC-010"]


def test_repeated_ids_are_reported_once():
    found = extract_citations("POL-017 applies. As POL-017 says, the limit binds.")
    assert [c.clause_id for c in found] == ["POL-017"]


def test_something_that_merely_looks_like_an_id_is_not_matched():
    assert extract_citations("POLICY-017 and POL-1 and KYC-12345") == []


def test_extracted_citations_carry_no_quote():
    """So a report built from free text can catch a bad rule id and nothing more.

    That limitation is why the agent is required to emit structured citations:
    a quote check needs a quote, and free text does not reliably delimit one.
    """
    assert all(c.quote == "" for c in extract_citations("POL-017 and POL-018"))


@pytest.mark.parametrize(
    ("left", "right", "equal"),
    [
        ("the  Insurer shall", "The Insurer shall", True),
        ("line one\nline two", "line one line two", True),
        ("twenty days", "thirty days", False),
    ],
)
def test_quote_normalisation_forgives_layout_but_not_wording(left, right, equal):
    assert (normalise_quote(left) == normalise_quote(right)) is equal


# ------------------------------------------------- against real retrieval output


def test_a_justification_grounded_in_real_retrieval_passes(config):
    """End to end on the offline path: retrieve, cite, check."""
    import dataclasses

    from doculens.rag.index import build_index

    offline = dataclasses.replace(
        config, rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy")
    )
    index = build_index(offline)
    hits = index.retriever(offline, "hybrid").search("who bears the excess on each claim", 5)
    retrieved = [hit.chunk_id for hit in hits]
    corpus = {cid: chunk.text for cid, chunk in index.chunks.items()}
    top = hits[0]
    report = check_citations(
        [Citation(clause_id=top.chunk_id, quote=corpus[top.chunk_id][:60])], retrieved, corpus
    )
    assert report.grounded, report.violations

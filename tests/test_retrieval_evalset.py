"""The retrieval eval set's own integrity, and the dev/test discipline.

These guard the evaluation rather than the retriever. A query set that drifted
into copying clause wording, or that stopped covering part of the corpus, would
keep producing numbers — better ones — while measuring less.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from doculens.eval.retrieval_eval import (
    RetrievalEvalError,
    check_coverage,
    evaluate_retriever,
    load_queries,
    score_query,
    summarise,
    tune_fusion,
)
from doculens.rag.corpus import load_clauses

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERIES = PROJECT_ROOT / "data" / "retrieval" / "queries.csv"


@pytest.fixture(scope="module")
def queries():
    """The committed query set."""
    if not QUERIES.is_file():
        pytest.skip("no retrieval query set on disk")
    return load_queries(QUERIES)


@pytest.fixture(scope="module")
def clauses():
    """The committed clause corpus."""
    found = load_clauses(PROJECT_ROOT / "data" / "corpus", PROJECT_ROOT)
    if not found:
        pytest.skip("no clause corpus on disk")
    return found


# -------------------------------------------------------------- coverage


def test_every_clause_has_at_least_two_queries(queries, clauses):
    """docs/DESIGN_DECISIONS.md requires full coverage, not coverage of the rule-linked clauses.

    Seven of the 52 clauses are referenced by rules. An eval built from those
    alone would measure retrieval over 13% of the corpus and report it as
    retrieval quality.
    """
    counts: dict[str, int] = {}
    for relevant in queries["relevant"]:
        for clause_id in relevant:
            counts[clause_id] = counts.get(clause_id, 0) + 1
    thin = {cid: counts.get(cid, 0) for c in clauses if counts.get(cid := c.clause_id, 0) < 2}
    assert not thin, f"clauses with fewer than two queries: {thin}"


def test_the_coverage_check_rejects_a_gap(queries, clauses):
    """Proof the check can fail, not just that it passes today."""
    with pytest.raises(RetrievalEvalError, match="no query"):
        check_coverage(queries, [c.clause_id for c in clauses] + ["POL-999"])


def test_the_coverage_check_rejects_an_unknown_clause_id(queries):
    with pytest.raises(RetrievalEvalError, match="unknown"):
        check_coverage(queries, ["POL-001"])


def test_the_committed_set_covers_the_committed_corpus(queries, clauses):
    check_coverage(queries, [c.clause_id for c in clauses])


def test_multi_clause_queries_are_present(queries):
    """Single-clause queries alone would never test fusion over two needs."""
    multi = queries[queries["kind"] == "multi"]
    assert len(multi) >= 5
    assert (multi["relevant"].map(len) >= 2).all()


# ------------------------------------------------------------ dev/test split


def test_dev_and_test_are_disjoint(queries):
    dev = set(queries[queries["split"] == "dev"]["query_id"])
    test = set(queries[queries["split"] == "test"]["query_id"])
    assert dev and test
    assert not dev & test


def test_both_splits_cover_every_clause(queries, clauses):
    """So a per-clause failure cannot hide in whichever split is not reported."""
    for split in ("dev", "test"):
        covered: set[str] = set()
        for relevant in queries[queries["split"] == split]["relevant"]:
            covered.update(relevant)
        assert covered == {c.clause_id for c in clauses}, f"{split} does not cover the corpus"


def test_tuning_refuses_test_queries(config, queries):
    """The guard that makes "tuned on dev, reported on test once" enforceable.

    Without it the discipline is a convention, and a convention is one careless
    call away from a number that means nothing.
    """
    from doculens.rag.index import build_index

    offline = dataclasses.replace(
        config, rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy")
    )
    index = build_index(offline)
    test_only = queries[queries["split"] == "test"]
    with pytest.raises(RetrievalEvalError, match="dev only"):
        tune_fusion(index, offline, test_only, {"rrf_k": (10.0,)})


# ------------------------------------------------- queries are paraphrases


def test_no_query_copies_a_five_word_span_from_its_clause(queries, clauses):
    """The property that keeps the eval from measuring string overlap.

    A query written while looking at its clause will drift towards that
    clause's wording. Five consecutive words is a generous floor and catching
    zero of them is the evidence that the queries are phrased as the issue
    rather than as the rule.
    """
    texts = {c.clause_id: c.text.lower() for c in clauses}
    copied = []
    for row in queries.itertuples(index=False):
        words = row.query.lower().split()
        for clause_id in row.relevant:
            body = texts.get(clause_id, "")
            for start in range(max(0, len(words) - 4)):
                if " ".join(words[start : start + 5]) in body:
                    copied.append((row.query_id, clause_id))
    assert not copied, f"queries copying clause wording: {copied}"


def test_no_query_contains_a_clause_identifier(queries):
    """Otherwise the query names its own answer."""
    import re

    offenders = [
        row.query_id
        for row in queries.itertuples(index=False)
        if re.search(r"\b(?:POL|KYC)-\d{3}\b", row.query)
    ]
    assert not offenders, offenders


def test_the_stated_relevant_count_matches_the_ids(queries):
    assert (queries["n_relevant"] == queries["relevant"].map(len)).all()


def test_loading_an_unknown_split_is_refused():
    with pytest.raises(RetrievalEvalError, match="no queries left"):
        load_queries(QUERIES, "holdout")


# ----------------------------------------------------------------- metrics


def test_recall_and_precision_use_the_documented_denominators():
    row = score_query(["A", "X", "B"], ["A", "B"], ks=(1, 3))
    assert row["recall@1"] == pytest.approx(0.5)
    assert row["precision@1"] == pytest.approx(1.0)
    assert row["recall@3"] == pytest.approx(1.0)
    assert row["precision@3"] == pytest.approx(2 / 3)


def test_mrr_uses_the_first_relevant_rank():
    assert score_query(["X", "A"], ["A"], ks=(3,))["rr"] == pytest.approx(0.5)
    assert score_query(["A", "X"], ["A"], ks=(3,))["rr"] == pytest.approx(1.0)


def test_a_query_with_nothing_relevant_retrieved_scores_zero():
    row = score_query(["X", "Y"], ["A"], ks=(1, 3))
    assert row["rr"] == 0.0
    assert row["first_rank"] is None
    assert row["recall@3"] == 0.0


def test_summarise_always_reports_the_query_count():
    """No figure from this module should be quotable without its n."""
    import pandas as pd

    rows = pd.DataFrame(
        [
            {"retriever": "r", "recall@1": 1.0, "precision@1": 1.0, "rr": 1.0},
            {"retriever": "r", "recall@1": 0.0, "precision@1": 0.0, "rr": 0.0},
        ]
    )
    table = summarise(rows)
    assert int(table.loc[0, "n_queries"]) == 2
    assert table.loc[0, "recall@1"] == pytest.approx(0.5)
    assert "mrr" in table.columns


def test_evaluation_runs_on_the_offline_retriever(config, queries):
    from doculens.rag.index import build_index

    offline = dataclasses.replace(
        config, rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy")
    )
    index = build_index(offline)
    scored = evaluate_retriever(index.retriever(offline, "hybrid"), queries.head(8), ks=(1, 5))
    assert len(scored) == 8
    assert {"recall@5", "precision@5", "rr", "retriever"} <= set(scored.columns)

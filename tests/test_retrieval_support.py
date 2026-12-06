"""The support gate, the leakage measurement and the paired bootstrap.

All offline: the TF-IDF embedder and the numpy store, no download.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from doculens.eval.retrieval_eval import (
    RetrievalEvalError,
    leakage_table,
    load_queries,
    paired_bootstrap,
    significance_table,
)
from doculens.rag.index import build_index
from doculens.rag.support import (
    SupportPolicy,
    evaluate_gate,
    idf_weights,
    lexical_overlap,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUERIES = PROJECT_ROOT / "data" / "retrieval" / "queries.csv"
UNANSWERABLE = PROJECT_ROOT / "data" / "retrieval" / "unanswerable.csv"


@pytest.fixture
def offline_config(config):
    """Config with the offline embedder and store."""
    return dataclasses.replace(
        config, rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy")
    )


# ------------------------------------------------------------------- leakage


def test_idf_gives_a_rare_term_more_weight_than_a_common_one():
    # "the" is in all four, "sat" in two, "quantum" in one.
    idf = idf_weights(["the cat sat", "the dog sat", "the bird flew", "the quantum thing"])
    assert idf["quantum"] > idf["sat"] > idf["the"]


def test_overlap_is_one_when_every_query_term_is_present():
    idf = idf_weights(["alpha beta gamma", "delta epsilon"])
    assert lexical_overlap("alpha beta", "alpha beta gamma", idf) == pytest.approx(1.0)


def test_overlap_is_zero_when_nothing_is_shared():
    idf = idf_weights(["alpha beta", "gamma delta"])
    assert lexical_overlap("alpha", "gamma delta", idf) == 0.0


def test_a_query_of_only_out_of_corpus_words_scores_zero():
    """The honest reading of "nothing to leak", rather than a divide by zero."""
    idf = idf_weights(["alpha beta"])
    assert lexical_overlap("zebra xylophone", "alpha beta", idf) == 0.0


def test_a_query_matched_only_on_common_words_scores_low():
    """The property that makes the leakage figure meaningful.

    Note what is *not* claimed: a query made entirely of common words scores
    1.0, and correctly so, because the measure is the share of *that query's*
    informative mass that the passage contains. The property worth testing is
    that a query carrying one rare term and one common one is not credited for
    matching only the common one.
    """
    corpus = [f"the clause number {n} shall apply" for n in range(20)] + ["subrogation"]
    idf = idf_weights(corpus)
    matched_rare = lexical_overlap("subrogation shall", "subrogation shall apply", idf)
    matched_common = lexical_overlap("subrogation shall", "the clause shall apply", idf)
    assert matched_common < 0.4, "matching only the common word should score low"
    assert matched_rare > matched_common


def test_the_leakage_table_reports_gold_and_best_other(offline_config):
    index = build_index(offline_config)
    queries = load_queries(QUERIES).head(10)
    table = leakage_table(queries, index.chunks)
    assert len(table) == 10
    assert {"gold_overlap", "best_other_overlap", "margin"} <= set(table.columns)
    assert (table["margin"] == table["gold_overlap"] - table["best_other_overlap"]).all()


def test_overlap_stays_within_zero_and_one(offline_config):
    index = build_index(offline_config)
    table = leakage_table(load_queries(QUERIES), index.chunks)
    for column in ("gold_overlap", "best_other_overlap"):
        assert table[column].between(0.0, 1.0).all()


# -------------------------------------------------------------- significance


def _toy(left_scores, right_scores, metric="recall@5"):
    """Long-format rows for two retrievers over the same queries."""
    rows = []
    for i, (a, b) in enumerate(zip(left_scores, right_scores, strict=True)):
        rows.append({"query_id": f"q{i}", "retriever": "L", metric: a})
        rows.append({"query_id": f"q{i}", "retriever": "R", metric: b})
    return pd.DataFrame(rows)


def test_a_consistent_lead_is_separable():
    """L beats R on every query, so the interval must exclude zero."""
    result = paired_bootstrap(_toy([1.0] * 30, [0.0] * 30), "recall@5", "L", "R")
    assert result["low"] > 0.0
    assert result["mean"] == pytest.approx(1.0)


def test_no_difference_is_not_separable():
    result = paired_bootstrap(_toy([1.0, 0.0] * 15, [1.0, 0.0] * 15), "recall@5", "L", "R")
    assert result["low"] <= 0.0 <= result["high"]
    assert result["mean"] == pytest.approx(0.0)


def test_a_tiny_lead_on_few_queries_is_not_separable():
    """The property this whole step exists to establish.

    One query different out of twenty is not evidence, and an interval that
    called it separable would be the wrong tool.
    """
    left = [1.0] * 11 + [0.0] * 9
    right = [1.0] * 10 + [0.0] * 10
    result = paired_bootstrap(_toy(left, right), "recall@5", "L", "R")
    assert result["low"] <= 0.0, "a one-query lead should not be separable"


def test_the_bootstrap_is_reproducible():
    frame = _toy([1.0, 0.5, 0.0] * 10, [0.5, 0.5, 0.5] * 10)
    first = paired_bootstrap(frame, "recall@5", "L", "R", seed=7)
    second = paired_bootstrap(frame, "recall@5", "L", "R", seed=7)
    assert first == second


def test_the_comparison_refuses_to_run_unpaired():
    """Dropping a query from one arm would quietly change the comparison."""
    frame = _toy([1.0] * 5, [0.0] * 5)
    frame = frame.drop(frame.index[-1])
    with pytest.raises(RetrievalEvalError, match="unpaired"):
        paired_bootstrap(frame, "recall@5", "L", "R")


def test_an_unknown_retriever_is_refused():
    with pytest.raises(RetrievalEvalError, match="no rows"):
        paired_bootstrap(_toy([1.0], [0.0]), "recall@5", "L", "MISSING")


def test_the_significance_table_covers_every_pair():
    frame = pd.concat(
        [_toy([1.0] * 10, [0.0] * 10), _toy([1.0] * 10, [0.5] * 10).replace({"R": "M"})]
    )
    table = significance_table(frame, metrics=("recall@5",))
    assert len(table) == 3
    assert {"separable", "low", "high", "mean"} <= set(table.columns)


# ------------------------------------------------------------- support gate


def test_a_clear_match_is_supported():
    policy = SupportPolicy(min_dense_similarity=0.45, min_bm25_terms=2)
    idf = idf_weights(["excess borne by the insured on each claim"])
    decision = policy.decide(
        "who bears the excess on each claim",
        "excess borne by the insured on each claim",
        0.60,
        idf,
    )
    assert decision.supported
    assert decision.bm25_terms >= 2


def test_a_low_similarity_is_not_supported():
    policy = SupportPolicy(min_dense_similarity=0.45, min_bm25_terms=2)
    idf = idf_weights(["excess borne by the insured on each claim"])
    decision = policy.decide(
        "who bears the excess on each claim",
        "excess borne by the insured on each claim",
        0.20,
        idf,
    )
    assert not decision.supported
    assert "dense" in decision.reason


def test_sharing_no_vocabulary_is_not_supported_however_close_the_vector():
    """The second signal exists for exactly this.

    A dense model will return something for any question. Requiring the
    passage to share informative vocabulary with the query is a cheap,
    independent check that the embedding is not the only thing agreeing.
    """
    policy = SupportPolicy(min_dense_similarity=0.45, min_bm25_terms=2)
    idf = idf_weights(["excess borne by the insured on each claim"])
    decision = policy.decide("will it rain tomorrow", "excess borne by the insured", 0.99, idf)
    assert not decision.supported
    assert "shared term" in decision.reason


def test_out_of_corpus_words_do_not_count_as_shared_terms():
    """A word appearing nowhere in the policy must not earn credit."""
    policy = SupportPolicy(min_bm25_terms=1)
    idf = idf_weights(["excess borne by the insured"])
    terms = policy.informative_terms("mutual funds returns", idf)
    assert terms == set()


def test_a_disabled_gate_supports_everything():
    """So a pipeline with no gate behaves exactly as it did before."""
    policy = SupportPolicy(enabled=False, min_dense_similarity=0.9, min_bm25_terms=9)
    decision = policy.decide("anything", "unrelated", 0.0, {})
    assert decision.supported
    assert "disabled" in decision.reason


def test_the_decision_reports_both_signals_for_an_escalation_note():
    policy = SupportPolicy()
    idf = idf_weights(["alpha beta gamma"])
    decision = policy.decide("alpha beta", "alpha beta gamma", 0.51, idf)
    assert decision.dense_similarity == pytest.approx(0.51)
    assert decision.bm25_terms == 2


def test_gate_scoring_names_the_two_error_rates():
    answerable = [SupportPolicy().decide("a", "a", 0.9, {"a": 1.0}) for _ in range(4)]
    unanswerable = [SupportPolicy().decide("z", "a", 0.9, {"a": 1.0}) for _ in range(2)]
    scored = evaluate_gate(answerable, unanswerable)
    assert scored["n_answerable"] == 4
    assert scored["false_support_rate"] == 0.0


# ------------------------------------------------------- end to end, offline


def test_the_gate_marks_an_answerable_query_supported(offline_config):
    index = build_index(offline_config)
    gated = index.gated(offline_config, "hybrid")
    hits = gated.search("who bears the excess on each claim", 3)
    assert hits
    assert all(hit.supported for hit in hits)


def test_the_gate_marks_an_out_of_corpus_query_unsupported(offline_config):
    """The behaviour the agent workflow's ESCALATE rule depends on.

    The query here shares almost no vocabulary with the corpus, so the
    shared-term check fails whichever embedder is configured. That matters
    because **the cosine floor is specific to the embedder it was tuned on**:
    0.45 was chosen against the sentence-transformers model, and the offline
    TF-IDF embedder puts an unrelated weather question at 0.461 — above the
    floor. The term check is what keeps the gate working across both, and
    docs/DESIGN_DECISIONS.md records the limitation.
    """
    index = build_index(offline_config)
    gated = index.gated(offline_config, "hybrid")
    query = "veterinary bills for a dog"
    decision = gated.decide(query)
    assert not decision.supported, decision.reason
    hits = gated.search(query, 3)
    assert hits, "the passages are still returned; only the verdict changes"
    assert not any(hit.supported for hit in hits)


def test_the_cosine_floor_does_not_transfer_between_embedders(offline_config):
    """Found by a test, so it is pinned rather than left as a surprise.

    The support threshold is a property of the embedding space. Switching
    `rag.embedder` without re-tuning it silently changes the gate's
    behaviour, and this records the specific case: an unrelated weather
    question scores 0.461 under TF-IDF+SVD, above the 0.45 floor tuned for
    the neural model.
    """
    index = build_index(offline_config)
    gated = index.gated(offline_config, "hybrid")
    decision = gated.decide("will it rain in Mumbai tomorrow afternoon")
    assert decision.dense_similarity > 0.40, (
        "if this drops, the offline embedder has changed and the note in "
        "docs/DESIGN_DECISIONS.md about embedder-specific thresholds needs revisiting"
    )


def test_the_verdict_is_per_query_not_per_passage(offline_config):
    """Whether anything answers the query is a property of the question."""
    index = build_index(offline_config)
    gated = index.gated(offline_config, "hybrid")
    hits = gated.search("who bears the excess on each claim", 5)
    assert len({hit.supported for hit in hits}) == 1


def test_the_unanswerable_set_is_split_and_disjoint():
    if not UNANSWERABLE.is_file():
        pytest.skip("no out-of-corpus query set on disk")
    frame = pd.read_csv(UNANSWERABLE)
    assert len(frame) == 30
    assert frame["split"].value_counts().to_dict() == {"dev": 15, "test": 15}
    assert frame["query_id"].is_unique
    assert frame["topic"].is_unique


def test_no_out_of_corpus_query_names_a_clause_or_shares_its_wording():
    """They must be out of corpus, not merely phrased differently."""
    import re

    from doculens.rag.corpus import load_clauses

    if not UNANSWERABLE.is_file():
        pytest.skip("no out-of-corpus query set on disk")
    frame = pd.read_csv(UNANSWERABLE)
    clauses = load_clauses(PROJECT_ROOT / "data" / "corpus", PROJECT_ROOT)
    bodies = " ".join(c.text.lower() for c in clauses)
    offenders = []
    for row in frame.itertuples(index=False):
        assert not re.search(r"\b(?:POL|KYC)-\d{3}\b", row.query)
        words = row.query.lower().split()
        for start in range(max(0, len(words) - 4)):
            if " ".join(words[start : start + 5]) in bodies:
                offenders.append(row.query_id)
    assert not offenders, offenders

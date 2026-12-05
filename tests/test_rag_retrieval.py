"""Chunking, fusion ordering, and the offline path that needs no download.

Every test here runs on the TF-IDF embedder and the numpy store, so the whole
file passes with no network, no model cache and no optional dependency. That
is not incidental: it is the property that keeps `pytest` runnable on a bare
clone, and there is a test below that asserts it directly rather than leaving
it to be true by accident.
"""

from __future__ import annotations

import dataclasses
import sys

import pytest

from doculens.rag.bm25 import BM25, tokenise
from doculens.rag.chunking import Chunk, chunk_clauses
from doculens.rag.corpus import Clause, load_clauses
from doculens.rag.embedders import EmbedderError, TfidfEmbedder
from doculens.rag.index import build_index, load_index, save_index
from doculens.rag.retrieval import (
    DEFAULT_RRF_K,
    reciprocal_rank_fusion,
)
from doculens.rag.stores import NumpyStore, VectorStoreError


def _clause(clause_id: str, title: str = "T", text: str = "body text here", **kwargs) -> Clause:
    """A clause with sensible defaults."""
    return Clause(
        clause_id=clause_id,
        title=title,
        category=kwargs.get("category", "exclusions"),
        tags=kwargs.get("tags", ("a",)),
        source=kwargs.get("source", "MSPW-2025, Clause 1"),
        text=text,
        path=f"data/corpus/{clause_id}.md",
    )


@pytest.fixture
def offline_config(config):
    """The config with the offline embedder and store selected."""
    return dataclasses.replace(
        config, rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy")
    )


# ------------------------------------------------------------------ chunking


def test_one_clause_becomes_exactly_one_chunk():
    """The documented design decision, asserted so a refactor cannot drift."""
    clauses = [_clause("POL-001"), _clause("POL-002"), _clause("KYC-001")]
    chunks = chunk_clauses(clauses)
    assert len(chunks) == len(clauses)


def test_the_chunk_id_is_the_clause_id():
    """A citation has to name the rule, so the ids cannot diverge."""
    chunks = chunk_clauses([_clause("POL-017")])
    assert chunks[0].chunk_id == chunks[0].clause_id == "POL-017"


def test_every_chunk_carries_the_metadata_a_citation_needs():
    chunk = chunk_clauses([_clause("POL-017", title="Limit of indemnity")])[0]
    assert chunk.title == "Limit of indemnity"
    assert chunk.category
    assert chunk.source
    assert chunk.path.endswith("POL-017.md")


def test_chunks_come_back_in_a_stable_order():
    """An index build has to be reproducible, so ordering cannot be input order."""
    forward = chunk_clauses([_clause("POL-002"), _clause("KYC-001"), _clause("POL-001")])
    backward = chunk_clauses([_clause("POL-001"), _clause("POL-002"), _clause("KYC-001")])
    assert [c.chunk_id for c in forward] == [c.chunk_id for c in backward]


def test_a_duplicate_clause_id_is_refused():
    """Two chunks with one id would make a citation ambiguous."""
    with pytest.raises(ValueError, match="duplicate clause ids"):
        chunk_clauses([_clause("POL-001"), _clause("POL-001", title="Other")])


def test_the_clause_body_is_not_altered():
    """Retrieved text is quoted in justifications, so it must stay verbatim."""
    body = "Cover commences at 00:00 hours, and not before."
    assert chunk_clauses([_clause("POL-001", text=body)])[0].text == body


def test_indexed_text_includes_the_title_and_category():
    """POL-001's body never says "start"; only its title can match that query."""
    chunk = chunk_clauses([_clause("POL-001", title="Commencement of cover")])[0]
    indexed = chunk.indexed_text()
    assert "Commencement of cover" in indexed
    assert "exclusions" in indexed
    assert chunk.text in indexed


def test_indexed_text_excludes_the_clause_id():
    """Otherwise a query containing "POL-017" retrieves it by lexical luck.

    That would flatter BM25 on exactly the queries the evaluation should be
    hardest on, so the identifier is deliberately kept out of the index.
    """
    assert "POL-017" not in chunk_clauses([_clause("POL-017")])[0].indexed_text()


def test_the_real_corpus_chunks_one_for_one(config):
    clauses = load_clauses(config.paths.corpus_dir, config.paths.root)
    chunks = chunk_clauses(clauses)
    assert len(chunks) == len(clauses) == 52
    assert len({c.chunk_id for c in chunks}) == 52


# ------------------------------------------------------------ fusion ordering


def test_fusion_ranks_a_document_both_arms_like_above_one_only():
    """The core RRF behaviour."""
    fused = reciprocal_rank_fusion({"bm25": ["A", "B"], "dense": ["B", "C"]}, k=10.0)
    assert [chunk_id for chunk_id, _ in fused][0] == "B"


def test_fusion_is_a_deterministic_total_order():
    """Ties break on id, not on dict iteration order."""
    first = reciprocal_rank_fusion({"x": ["A", "B"], "y": ["B", "A"]}, k=10.0)
    second = reciprocal_rank_fusion({"y": ["B", "A"], "x": ["A", "B"]}, k=10.0)
    assert first == second


def test_fusion_scores_decrease_with_rank():
    fused = reciprocal_rank_fusion({"only": ["A", "B", "C"]}, k=10.0)
    scores = [score for _, score in fused]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) == 3


def test_weights_can_reorder_the_fusion():
    """The knob tuned on dev must actually move the ranking.

    The two lists share nothing on purpose. An earlier version of this test
    put a document in both and then asserted the weights decided the winner,
    which is false: appearing twice beat either weight, so the test was
    checking the shared-document bonus and not the weights at all.
    """
    rankings = {"bm25": ["A"], "dense": ["B"]}
    bm25_first = reciprocal_rank_fusion(rankings, {"bm25": 5.0, "dense": 1.0}, k=10.0)
    dense_first = reciprocal_rank_fusion(rankings, {"bm25": 1.0, "dense": 5.0}, k=10.0)
    assert bm25_first[0][0] == "A"
    assert dense_first[0][0] == "B"


def test_a_large_k_flattens_rank_and_rewards_appearing_twice():
    """Why the paper's k=60 was wrong for a 52-document corpus.

    With k large relative to the candidate depth, the gap between rank 1 and
    rank 20 is smaller than the bonus for being in both lists, so a document
    one arm ranks first alone loses to one both arms rank poorly. That is a
    real property of RRF and it is why k was tuned rather than taken on trust.
    """
    rankings = {
        "bm25": [f"X{i}" for i in range(1, 20)] + ["SHARED"],
        "dense": ["ALONE"] + [f"Y{i}" for i in range(1, 19)] + ["SHARED"],
    }
    flat = reciprocal_rank_fusion(rankings, k=60.0)
    sharp = reciprocal_rank_fusion(rankings, k=1.0)
    assert flat[0][0] == "SHARED", "with k=60 appearing twice should win"
    assert sharp[0][0] == "ALONE", "with k=1 rank 1 should win"


def test_a_negative_k_is_refused():
    """It would cross zero in the denominator and invert the ranking."""
    with pytest.raises(ValueError, match="rrf k must be >= 0"):
        reciprocal_rank_fusion({"a": ["A"]}, k=-1.0)


def test_fusion_of_nothing_is_empty():
    assert reciprocal_rank_fusion({"a": [], "b": []}, k=DEFAULT_RRF_K) == []


# -------------------------------------------------------------------- bm25


def test_tokenisation_keeps_words_that_carry_legal_meaning():
    """No stop-word list: "shall", "not" and "before" are load-bearing here."""
    tokens = tokenise("Cover shall NOT attach before 00:00 hours.")
    assert "shall" in tokens
    assert "not" in tokens
    assert "00" in tokens


def test_bm25_ranks_the_document_containing_the_query_terms_first():
    index = BM25()
    index.fit(
        ["a", "b", "c"],
        [
            "waiting period for add on covers ninety days",
            "excess borne by the insured on each claim",
            "subrogation rights against a third party",
        ],
    )
    assert index.search("ninety day waiting period", 1)[0][0] == "a"


def test_bm25_ties_break_deterministically():
    index = BM25()
    index.fit(["b", "a"], ["identical text here", "identical text here"])
    assert [doc for doc, _ in index.search("identical", 2)] == ["a", "b"]


def test_bm25_refuses_to_search_before_fitting():
    with pytest.raises(ValueError, match="must be fitted"):
        BM25().search("anything", 1)


def test_bm25_on_an_empty_corpus_is_refused():
    with pytest.raises(ValueError, match="empty corpus"):
        BM25().fit([], [])


# ------------------------------------------------------------------- stores


def test_the_store_refuses_unnormalised_vectors():
    """Inner product is only cosine for unit vectors.

    A store that ranked by raw dot product would favour longer clauses and
    look entirely plausible doing it, which is why this is an error and not a
    silent normalisation.
    """
    import numpy as np

    store = NumpyStore()
    with pytest.raises(VectorStoreError, match="not unit length"):
        store.add(["a"], np.array([[3.0, 4.0]], dtype=np.float32))


def test_an_all_zero_vector_is_allowed():
    """A query sharing no vocabulary with the corpus is "no match", not an error."""
    import numpy as np

    store = NumpyStore()
    store.add(["a", "b"], np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32))
    assert len(store) == 2


def test_searching_an_empty_store_is_refused():
    import numpy as np

    with pytest.raises(VectorStoreError, match="empty"):
        NumpyStore().search(np.array([1.0, 0.0], dtype=np.float32), 1)


def test_a_dimension_mismatch_is_refused():
    import numpy as np

    store = NumpyStore()
    store.add(["a"], np.array([[1.0, 0.0]], dtype=np.float32))
    with pytest.raises(VectorStoreError, match="dims"):
        store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), 1)


# ------------------------------------------------- the offline path, no download


def test_the_offline_embedder_needs_no_network_and_no_model(offline_config):
    """The property that keeps the suite runnable on a bare clone.

    Asserted rather than assumed: `sentence_transformers` must not even be
    imported by this path, so a clone without the ml extra behaves the same
    as this test run.
    """
    before = "sentence_transformers" in sys.modules
    index = build_index(offline_config)
    assert len(index.chunks) == 52
    assert index.embedder.name == "tfidf_svd"
    if not before:
        assert "sentence_transformers" not in sys.modules, (
            "the offline path imported the optional dependency"
        )


def test_the_offline_embedder_is_deterministic(offline_config):
    """Two builds of the same corpus must give identical vectors."""
    import numpy as np

    first = build_index(offline_config)
    second = build_index(offline_config)
    query = "when does cover begin"
    a = first.embedder.encode([query])
    b = second.embedder.encode([query])
    assert np.allclose(a, b)
    assert first.fingerprint == second.fingerprint


def test_the_offline_embedder_produces_unit_vectors(offline_config):
    import numpy as np

    index = build_index(offline_config)
    vectors = index.embedder.encode([c.indexed_text() for c in index.chunks.values()])
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_encoding_before_fitting_is_refused():
    with pytest.raises(EmbedderError, match="must be fitted"):
        TfidfEmbedder().encode(["anything"])


def test_fitting_on_an_empty_corpus_is_refused():
    with pytest.raises(EmbedderError, match="empty corpus"):
        TfidfEmbedder().fit([])


def test_all_three_retrievers_work_offline(offline_config):
    index = build_index(offline_config)
    for kind in ("bm25", "dense", "hybrid"):
        hits = index.retriever(offline_config, kind).search("when does cover begin", 3)
        assert len(hits) == 3
        assert all(hit.source for hit in hits), "every hit needs a citable source"


def test_the_reranker_is_off_by_default(offline_config):
    """A cross-encoder per query, by default, would be paying for an unproven fix."""
    assert offline_config.rag.rerank is False
    retriever = build_index(offline_config).retriever(offline_config, "hybrid")
    assert retriever.reranker is None


def test_the_reranker_is_attached_when_config_asks(offline_config):
    asked = dataclasses.replace(
        offline_config, rag=dataclasses.replace(offline_config.rag, rerank=True)
    )
    retriever = build_index(asked).retriever(asked, "hybrid")
    assert retriever.reranker is not None


# ------------------------------------------------------------ index integrity


def test_an_index_round_trips_through_disk(offline_config, tmp_path):
    relocated = dataclasses.replace(
        offline_config,
        paths=dataclasses.replace(offline_config.paths, outputs_dir=tmp_path),
    )
    index = build_index(relocated)
    save_index(relocated, index)
    loaded = load_index(relocated)
    assert set(loaded.chunks) == set(index.chunks)
    assert loaded.fingerprint == index.fingerprint


def test_loading_an_index_built_by_another_embedder_is_refused(offline_config, tmp_path):
    """Querying across embedding spaces returns plausible nonsense.

    This is the failure that does not announce itself: the search succeeds,
    the scores look like scores, and the ranking is meaningless. So the
    manifest records the embedder and a mismatch is an error.
    """
    relocated = dataclasses.replace(
        offline_config,
        paths=dataclasses.replace(offline_config.paths, outputs_dir=tmp_path),
    )
    save_index(relocated, build_index(relocated))
    other = dataclasses.replace(
        relocated, rag=dataclasses.replace(relocated.rag, embedder="sentence_transformers")
    )
    with pytest.raises(VectorStoreError, match="embedder"):
        load_index(other)


def test_loading_an_index_built_against_another_corpus_is_refused(offline_config, tmp_path):
    """A clause edit must invalidate the index, not be silently ignored."""
    relocated = dataclasses.replace(
        offline_config,
        paths=dataclasses.replace(offline_config.paths, outputs_dir=tmp_path),
    )
    save_index(relocated, build_index(relocated))
    manifest = tmp_path / "rag_index" / "index_manifest.json"
    import json

    payload = json.loads(manifest.read_text())
    payload["fingerprint"] = "0000000000000000"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(VectorStoreError, match="corpus"):
        load_index(relocated)


def test_loading_with_no_index_present_says_what_to_run(offline_config, tmp_path):
    relocated = dataclasses.replace(
        offline_config,
        paths=dataclasses.replace(offline_config.paths, outputs_dir=tmp_path),
    )
    with pytest.raises(VectorStoreError, match="build-index"):
        load_index(relocated)


def test_the_corpus_fingerprint_changes_when_a_clause_changes():
    from doculens.rag.index import corpus_fingerprint

    base = chunk_clauses([_clause("POL-001", text="original text here")])
    edited = chunk_clauses([_clause("POL-001", text="edited text here")])
    assert corpus_fingerprint(base) != corpus_fingerprint(edited)


def test_a_stale_index_returning_an_unknown_chunk_is_caught(offline_config):
    """Rather than silently dropping a hit or raising a KeyError deep inside."""
    from doculens.rag.retrieval import DenseRetriever, RetrievalError

    index = build_index(offline_config)
    thinned = {k: v for k, v in index.chunks.items() if k != "POL-001"}
    retriever = DenseRetriever(index.embedder, index.store, thinned)
    with pytest.raises(RetrievalError, match="stale"):
        retriever.search("when does cover commence at 00:00 hours", 10)


def test_a_chunk_model_is_immutable():
    """Retrieved text must not be editable in flight."""
    chunk = Chunk(
        chunk_id="POL-001",
        clause_id="POL-001",
        title="T",
        category="c",
        tags=(),
        source="s",
        text="body",
        path="p",
    )
    with pytest.raises(Exception):  # noqa: B017 - pydantic's own error type
        chunk.text = "rewritten"

"""Building, saving and loading the retrieval index, chosen by config.

The index is three things that must agree with each other: the chunks, the
dense vectors, and the embedder that produced them. A manifest records the
embedder name and version alongside the corpus fingerprint, and a load that
finds a mismatch **refuses** rather than searching anyway. Querying vectors
from one model against an index built by another is the kind of failure that
returns plausible nonsense instead of an error.

BM25 is refitted on load rather than persisted. It is a few counters over 52
short documents and takes milliseconds, so storing it would add a second
serialisation format to keep in sync for no measurable saving.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from doculens.config import Config
from doculens.rag.base import RetrievedChunk
from doculens.rag.bm25 import BM25
from doculens.rag.chunking import Chunk, chunk_clauses
from doculens.rag.corpus import load_clauses
from doculens.rag.embedders import (
    Embedder,
    EmbedderError,
    SentenceTransformerEmbedder,
    TfidfEmbedder,
)
from doculens.rag.retrieval import (
    BM25Retriever,
    CrossEncoderReranker,
    DenseRetriever,
    FusionConfig,
    HybridRetriever,
)
from doculens.rag.stores import FaissStore, NumpyStore, VectorStore, VectorStoreError
from doculens.rag.support import SupportDecision, SupportPolicy, idf_weights

logger = logging.getLogger(__name__)

EMBEDDERS = ("sentence_transformers", "tfidf")
"""Embedder implementations selectable through ``rag.embedder``."""

STORES = ("numpy", "faiss")
"""Vector stores selectable through ``rag.store``."""

MANIFEST_NAME = "index_manifest.json"
VECTORS_NAME = "vectors"


def build_embedder(config: Config, embedder: str | None = None) -> Embedder:
    """Build the configured embedder.

    Args:
        config: Validated configuration.
        embedder: Override for ``rag.embedder``.

    Returns:
        The embedder.

    Raises:
        EmbedderError: If the name is unknown.
    """
    name = embedder or config.rag.embedder
    if name not in EMBEDDERS:
        raise EmbedderError(f"unknown rag.embedder {name!r}; available: {list(EMBEDDERS)}")
    if name == "tfidf":
        return TfidfEmbedder(dims=config.rag.svd_dims, seed=config.seed)
    return SentenceTransformerEmbedder(model=config.rag.model, batch_size=config.rag.batch_size)


def build_store(config: Config, store: str | None = None) -> VectorStore:
    """Build the configured vector store.

    Args:
        config: Validated configuration.
        store: Override for ``rag.store``.

    Returns:
        An empty store.

    Raises:
        VectorStoreError: If the name is unknown.
    """
    name = store or config.rag.store
    if name not in STORES:
        raise VectorStoreError(f"unknown rag.store {name!r}; available: {list(STORES)}")
    return NumpyStore() if name == "numpy" else FaissStore()


def corpus_fingerprint(chunks: list[Chunk]) -> str:
    """Return a stable digest of the indexed corpus.

    Args:
        chunks: The chunks being indexed.

    Returns:
        A short hex digest over every chunk id and its indexed text, so a
        clause edit invalidates the index.
    """
    digest = hashlib.sha256()
    for chunk in sorted(chunks, key=lambda chunk: chunk.chunk_id):
        digest.update(chunk.chunk_id.encode("utf-8"))
        digest.update(chunk.indexed_text().encode("utf-8"))
    return digest.hexdigest()[:16]


class SupportGated:
    """Wraps a retriever so every result carries a support verdict.

    The gate is applied once per query, from the *dense* similarity and the
    shared-term count, never from the wrapped retriever's own score. That is
    deliberate: the fused hybrid score is nearly constant and cannot
    distinguish a real match from the nearest of 52 clauses, which is
    measured in docs/DESIGN_DECISIONS.md.
    """

    def __init__(self, inner, index: RetrievalIndex, policy: SupportPolicy) -> None:
        """Wrap ``inner``.

        Args:
            inner: The retriever to wrap.
            index: The index, for the dense arm and the corpus IDF.
            policy: The configured gate.
        """
        self.inner = inner
        self.index = index
        self.policy = policy
        self.name = getattr(inner, "name", "unknown")

    def decide(self, query: str) -> SupportDecision:
        """Return the support decision for one query.

        Args:
            query: The query.

        Returns:
            The decision, usable on its own by an agent that only needs the
            verdict and not the passages.
        """
        dense = DenseRetriever(self.index.embedder, self.index.store, self.index.chunks)
        best = dense.search(query, 1)
        similarity = best[0].score if best else 0.0
        top_text = self.index.chunks[best[0].chunk_id].indexed_text() if best else ""
        return self.policy.decide(query, top_text, similarity, self.index.idf)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Retrieve, then stamp every hit with the query's support verdict.

        Args:
            query: The query.
            top_k: How many to return.

        Returns:
            The wrapped retriever's results, carrying ``supported``.
        """
        hits = self.inner.search(query, top_k)
        decision = self.decide(query)
        if not decision.supported:
            logger.info("no supporting clause for %r: %s", query, decision.reason)
        return [
            RetrievedChunk(
                chunk_id=hit.chunk_id,
                text=hit.text,
                score=hit.score,
                source=hit.source,
                supported=decision.supported,
            )
            for hit in hits
        ]


@dataclass(frozen=True)
class RetrievalIndex:
    """Everything needed to retrieve, loaded and consistent.

    Attributes:
        chunks: Chunk lookup by id.
        bm25: Fitted lexical index.
        embedder: The embedder the vectors came from.
        store: The populated vector store.
        fingerprint: Corpus digest the index was built against.
        idf: Corpus IDF weights, used by the support gate.
    """

    chunks: dict[str, Chunk]
    bm25: BM25
    embedder: Embedder
    store: VectorStore
    fingerprint: str
    idf: dict[str, float]

    def retriever(self, config: Config, kind: str = "hybrid"):
        """Build a retriever over this index.

        Args:
            config: Validated configuration, for fusion settings.
            kind: ``bm25``, ``dense`` or ``hybrid``.

        Returns:
            The retriever.

        Raises:
            ValueError: If the kind is unknown.
        """
        lexical = BM25Retriever(self.bm25, self.chunks)
        dense = DenseRetriever(self.embedder, self.store, self.chunks)
        if kind == "bm25":
            return lexical
        if kind == "dense":
            return dense
        if kind != "hybrid":
            raise ValueError(f"unknown retriever {kind!r}; expected bm25, dense or hybrid")
        fusion = FusionConfig(
            k=config.rag.rrf_k,
            candidates=config.rag.candidates,
            bm25_weight=config.rag.bm25_weight,
            dense_weight=config.rag.dense_weight,
        )
        reranker = CrossEncoderReranker(config.rag.rerank_model) if config.rag.rerank else None
        return HybridRetriever(lexical, dense, self.chunks, fusion, reranker)

    def gated(self, config: Config, kind: str = "hybrid") -> SupportGated:
        """Build a retriever whose results carry a support verdict.

        Args:
            config: Validated configuration.
            kind: ``bm25``, ``dense`` or ``hybrid``.

        Returns:
            The wrapped retriever.
        """
        policy = SupportPolicy(
            enabled=config.rag.support_gate,
            min_dense_similarity=config.rag.min_dense_similarity,
            min_bm25_terms=config.rag.min_bm25_terms,
        )
        return SupportGated(self.retriever(config, kind), self, policy)


def index_dir(config: Config) -> Path:
    """Return where the index lives.

    Args:
        config: Validated configuration.

    Returns:
        The directory, under ``outputs/`` so it is gitignored.
    """
    return config.paths.outputs_dir / "rag_index"


def build_index(config: Config, embedder: str | None = None, store: str | None = None):
    """Build the index from the clause corpus and return it.

    Args:
        config: Validated configuration.
        embedder: Override for ``rag.embedder``.
        store: Override for ``rag.store``.

    Returns:
        The built :class:`RetrievalIndex`.

    Raises:
        CorpusError: If the clause corpus is missing or malformed.
    """
    clauses = load_clauses(config.paths.corpus_dir, config.paths.root)
    chunks = chunk_clauses(clauses)
    texts = [chunk.indexed_text() for chunk in chunks]
    ids = [chunk.chunk_id for chunk in chunks]

    lexical = BM25(k1=config.rag.bm25_k1, b=config.rag.bm25_b)
    lexical.fit(ids, texts)

    model = build_embedder(config, embedder)
    model.fit(texts)
    vectors = model.encode(texts)
    vector_store = build_store(config, store)
    vector_store.add(ids, vectors)

    logger.info(
        "built index: %d chunks, embedder=%s dims=%d store=%s",
        len(chunks),
        model.version(),
        vectors.shape[1],
        getattr(vector_store, "name", "?"),
    )
    return RetrievalIndex(
        chunks={chunk.chunk_id: chunk for chunk in chunks},
        bm25=lexical,
        embedder=model,
        store=vector_store,
        fingerprint=corpus_fingerprint(chunks),
        idf=idf_weights(texts),
    )


def save_index(config: Config, index: RetrievalIndex) -> Path:
    """Persist the vectors and a manifest describing them.

    Args:
        config: Validated configuration.
        index: The built index.

    Returns:
        The directory written to.
    """
    directory = index_dir(config)
    directory.mkdir(parents=True, exist_ok=True)
    suffix = ".npz" if getattr(index.store, "name", "") == "numpy" else ".faiss"
    index.store.save(directory / f"{VECTORS_NAME}{suffix}")
    (directory / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "embedder": getattr(index.embedder, "name", "unknown"),
                "embedder_version": index.embedder.version(),
                "store": getattr(index.store, "name", "unknown"),
                "n_chunks": len(index.chunks),
                "fingerprint": index.fingerprint,
                "bm25_k1": config.rag.bm25_k1,
                "bm25_b": config.rag.bm25_b,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("saved index to %s", directory)
    return directory


def load_index(config: Config) -> RetrievalIndex:
    """Load a saved index, refusing a stale or mismatched one.

    Args:
        config: Validated configuration.

    Returns:
        The loaded index.

    Raises:
        VectorStoreError: If no index exists, or if it was built with a
            different embedder or against a different corpus.
    """
    directory = index_dir(config)
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise VectorStoreError(f"no index at {directory}; run `doculens build-index`")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    clauses = load_clauses(config.paths.corpus_dir, config.paths.root)
    chunks = chunk_clauses(clauses)
    fingerprint = corpus_fingerprint(chunks)
    if manifest.get("fingerprint") != fingerprint:
        raise VectorStoreError(
            f"the index was built against corpus {manifest.get('fingerprint')} but the "
            f"corpus is now {fingerprint}; rebuild with `doculens build-index`"
        )

    model = build_embedder(config)
    wanted = getattr(model, "name", "unknown")
    if manifest.get("embedder") != wanted:
        raise VectorStoreError(
            f"the index was built with embedder {manifest.get('embedder')!r} but config "
            f"asks for {wanted!r}; querying across embedding spaces returns plausible "
            "nonsense, so rebuild the index or change rag.embedder"
        )
    texts = [chunk.indexed_text() for chunk in chunks]
    model.fit(texts)
    if model.version() != manifest.get("embedder_version"):
        raise VectorStoreError(
            f"embedder version changed: index has {manifest.get('embedder_version')!r}, "
            f"config produces {model.version()!r}; rebuild the index"
        )

    vector_store = build_store(config)
    suffix = ".npz" if getattr(vector_store, "name", "") == "numpy" else ".faiss"
    vector_store.load(directory / f"{VECTORS_NAME}{suffix}")

    lexical = BM25(
        k1=float(manifest.get("bm25_k1", config.rag.bm25_k1)),
        b=float(manifest.get("bm25_b", config.rag.bm25_b)),
    )
    lexical.fit([chunk.chunk_id for chunk in chunks], texts)
    return RetrievalIndex(
        chunks={chunk.chunk_id: chunk for chunk in chunks},
        bm25=lexical,
        embedder=model,
        store=vector_store,
        fingerprint=fingerprint,
        idf=idf_weights(texts),
    )

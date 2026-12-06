"""Retrievers: BM25, dense, and the reciprocal-rank fusion of the two.

Three retrievers behind one Protocol, all returning
:class:`~doculens.rag.base.RetrievedChunk` with ``source`` populated, because a
decision has to cite where a rule came from.

**Why reciprocal rank fusion rather than score blending.** BM25 scores are
unbounded sums of idf terms; cosine similarities live in [-1, 1]. Normalising
them onto a common scale means choosing a normalisation, and every choice
(min-max over the returned window, z-score, softmax) is a free parameter that
changes the ranking and has to be tuned on something. RRF throws the scores
away and keeps only the ranks:

    score(d) = sum over retrievers of weight / (k + rank(d))

so it is scale-free by construction, has one real parameter (``k``), and cannot
be destabilised by one retriever's scores drifting. The cost is real and worth
stating: RRF discards magnitude, so a document that one retriever ranks first
with overwhelming confidence is treated the same as one it ranks first
narrowly.

The reranker is **off by default**. It is a second model over the top-n, and
turning it on by default would mean every retrieval paid for a cross-encoder
forward pass to improve an ordering this evaluation has not shown to be wrong.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from doculens.rag.base import RetrievedChunk
from doculens.rag.bm25 import BM25
from doculens.rag.chunking import Chunk
from doculens.rag.embedders import Embedder
from doculens.rag.stores import VectorStore

logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60.0
"""The constant from the original RRF paper. Tuned on dev, not assumed."""

DEFAULT_CANDIDATES = 20
"""How deep each retriever goes before fusion. Also tuned on dev."""


class RetrievalError(RuntimeError):
    """Raised when a retriever cannot answer."""


def _as_chunks(
    scored: Sequence[tuple[str, float]],
    chunks: Mapping[str, Chunk],
) -> list[RetrievedChunk]:
    """Attach chunk metadata to scored ids.

    Args:
        scored: ``(chunk_id, score)`` pairs, best first.
        chunks: Chunk lookup by id.

    Returns:
        Retrieved chunks, carrying the citable source.

    Raises:
        RetrievalError: If an id is not in the corpus, which means the index
            and the corpus have diverged.
    """
    results = []
    for chunk_id, score in scored:
        chunk = chunks.get(chunk_id)
        if chunk is None:
            raise RetrievalError(
                f"index returned unknown chunk {chunk_id!r}; the index is stale, rebuild it"
            )
        results.append(
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(score),
                source=f"{chunk.clause_id} — {chunk.title} ({chunk.source})",
            )
        )
    return results


class BM25Retriever:
    """Lexical retrieval over the clause corpus."""

    name = "bm25"

    def __init__(self, index: BM25, chunks: Mapping[str, Chunk]) -> None:
        """Initialise with a fitted index.

        Args:
            index: A fitted :class:`~doculens.rag.bm25.BM25`.
            chunks: Chunk lookup by id.
        """
        self.index = index
        self.chunks = dict(chunks)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return the best lexical matches.

        Args:
            query: Natural-language query.
            top_k: How many to return.

        Returns:
            Retrieved chunks, best first.
        """
        return _as_chunks(self.index.search(query, top_k), self.chunks)


class DenseRetriever:
    """Embedding retrieval over a vector store."""

    name = "dense"

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        chunks: Mapping[str, Chunk],
    ) -> None:
        """Initialise with a fitted embedder and a populated store.

        Args:
            embedder: The embedder used to build the index. Using a different
                one at query time would compare vectors from two spaces.
            store: The populated vector store.
            chunks: Chunk lookup by id.
        """
        self.embedder = embedder
        self.store = store
        self.chunks = dict(chunks)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Return the nearest clauses in embedding space.

        Args:
            query: Natural-language query.
            top_k: How many to return.

        Returns:
            Retrieved chunks, best first.
        """
        vector = self.embedder.encode([query])
        if vector.shape[0] == 0:
            return []
        return _as_chunks(self.store.search(vector[0], top_k), self.chunks)


@dataclass(frozen=True)
class FusionConfig:
    """Settings for reciprocal rank fusion.

    Attributes:
        k: RRF constant. Larger values flatten the contribution of rank, so a
            document has to be ranked well by both retrievers to win.
        candidates: How deep each retriever goes before fusion.
        bm25_weight: Weight on the lexical retriever's ranks.
        dense_weight: Weight on the dense retriever's ranks.
    """

    k: float = DEFAULT_RRF_K
    candidates: int = DEFAULT_CANDIDATES
    bm25_weight: float = 1.0
    dense_weight: float = 1.0


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[str]],
    weights: Mapping[str, float] | None = None,
    k: float = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    """Fuse several ranked id lists into one.

    Args:
        rankings: ``retriever name -> ids, best first``.
        weights: Optional per-retriever weight, defaulting to 1.0.
        k: RRF constant.

    Returns:
        ``(chunk_id, fused score)`` best first. Ties break on chunk id, so the
        output is a deterministic total order rather than dependent on dict
        iteration.

    Raises:
        ValueError: If ``k`` is negative, which would make the denominator
            cross zero and invert the ranking.
    """
    if k < 0:
        raise ValueError(f"rrf k must be >= 0, got {k}")
    weights = dict(weights or {})
    fused: dict[str, float] = {}
    for retriever, ids in rankings.items():
        weight = float(weights.get(retriever, 1.0))
        for rank, chunk_id in enumerate(ids, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    """BM25 and dense retrieval, combined by reciprocal rank fusion."""

    name = "hybrid"

    def __init__(
        self,
        lexical: BM25Retriever,
        dense: DenseRetriever,
        chunks: Mapping[str, Chunk],
        fusion: FusionConfig | None = None,
        reranker: object | None = None,
    ) -> None:
        """Initialise with both retrievers.

        Args:
            lexical: The BM25 retriever.
            dense: The dense retriever.
            chunks: Chunk lookup by id.
            fusion: Fusion settings.
            reranker: Optional reranker with a ``rerank(query, chunks)``
                method. ``None`` means no reranking, which is the default.
        """
        self.lexical = lexical
        self.dense = dense
        self.chunks = dict(chunks)
        self.fusion = fusion or FusionConfig()
        self.reranker = reranker

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Retrieve from both arms, fuse, then optionally rerank.

        Args:
            query: Natural-language query.
            top_k: How many to return.

        Returns:
            Retrieved chunks, best first.
        """
        depth = max(int(self.fusion.candidates), int(top_k))
        lexical = [chunk.chunk_id for chunk in self.lexical.search(query, depth)]
        dense = [chunk.chunk_id for chunk in self.dense.search(query, depth)]
        fused = reciprocal_rank_fusion(
            {"bm25": lexical, "dense": dense},
            {"bm25": self.fusion.bm25_weight, "dense": self.fusion.dense_weight},
            k=self.fusion.k,
        )
        results = _as_chunks(fused[: max(0, int(top_k))], self.chunks)
        if self.reranker is not None:
            results = self.reranker.rerank(query, results)
        return results


class CrossEncoderReranker:
    """Reranks fused results with a cross-encoder. Off unless config asks.

    A cross-encoder scores the query and passage together, which is more
    accurate than comparing two independent embeddings and far more expensive:
    it is one forward pass per candidate rather than one per query. It is
    behind a flag because this evaluation has not shown the fused ordering to
    be the weak link, and paying for a model to fix a problem that has not been
    demonstrated is how a pipeline gets slow for nothing.
    """

    name = "cross_encoder"

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        """Note the model to load, without loading it.

        Args:
            model: Cross-encoder identifier.
        """
        self.model = model
        self._encoder = None

    def _load(self):
        """Load the cross-encoder on first use.

        Returns:
            The loaded ``CrossEncoder``.

        Raises:
            RetrievalError: If the optional dependency is missing.
        """
        if self._encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RetrievalError(
                    "sentence-transformers is not installed, so the reranker cannot "
                    "run. Set rag.rerank: false (the default) or install the ml extra."
                ) from exc
            self._encoder = CrossEncoder(self.model)
        return self._encoder

    def rerank(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
        """Rescore and reorder candidates.

        Args:
            query: The query.
            chunks: Candidates from fusion.

        Returns:
            The same chunks, reordered, carrying cross-encoder scores.
        """
        if not chunks:
            return []
        encoder = self._load()
        scores = encoder.predict([(query, chunk.text) for chunk in chunks])
        rescored = [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(score),
                source=chunk.source,
            )
            for chunk, score in zip(chunks, np.asarray(scores).reshape(-1), strict=True)
        ]
        rescored.sort(key=lambda chunk: (-chunk.score, chunk.chunk_id))
        return rescored

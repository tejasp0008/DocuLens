"""Vector stores behind a Protocol, chosen by config.

:class:`NumpyStore`
    Brute-force exact search over a dense matrix. The default, and for this
    corpus it is also the *correct* choice rather than a fallback: 52 vectors
    of 384 dimensions is a 78 KB matrix, and an exhaustive dot product over it
    is both faster and exact where an approximate index would be neither. It
    needs no optional dependency and it persists as a single ``.npz``.

:class:`FaissStore`
    A FAISS flat inner-product index, selectable with ``rag.store: faiss``.
    It exists because the Protocol has to be shown to work with a real vector
    database rather than only with the implementation written to fit it, and
    because a corpus of real policy wordings would outgrow brute force.

Both assume **unit-normalised vectors**, so inner product is cosine
similarity. That assumption is made once, in the embedders, and asserted here
rather than trusted: a store that silently ranked by un-normalised dot product
would return longer clauses first and look plausible doing it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

_NORM_TOLERANCE = 1e-3


class VectorStoreError(RuntimeError):
    """Raised when a store cannot be built, loaded or queried."""


@runtime_checkable
class VectorStore(Protocol):
    """Structural type of a vector store over chunk ids."""

    name: str

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        """Index ``vectors``, each identified by the matching entry in ``ids``."""
        ...

    def search(self, vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Return ``(chunk_id, score)`` for the nearest entries, best first."""
        ...

    def save(self, path: Path) -> None:
        """Persist the index under ``path``."""
        ...

    def load(self, path: Path) -> None:
        """Load an index previously saved to ``path``."""
        ...

    def __len__(self) -> int:
        """Return how many vectors are indexed."""
        ...


def _check_normalised(vectors: np.ndarray) -> np.ndarray:
    """Return ``vectors`` as float32, refusing anything not unit length.

    Args:
        vectors: Row vectors to check.

    Returns:
        The vectors as float32.

    Raises:
        VectorStoreError: If any non-zero row is not unit length.
    """
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        raise VectorStoreError(f"expected a 2-D array of row vectors, got shape {matrix.shape}")
    norms = np.linalg.norm(matrix, axis=1)
    offenders = np.abs(norms - 1.0) > _NORM_TOLERANCE
    offenders &= norms > 0.0
    if offenders.any():
        worst = float(norms[offenders].max())
        raise VectorStoreError(
            f"{int(offenders.sum())} vector(s) are not unit length (worst norm {worst:.4f}). "
            "Inner product is only cosine similarity for normalised vectors; "
            "normalise in the embedder."
        )
    return matrix


class NumpyStore:
    """Exact brute-force store over a dense matrix."""

    name = "numpy"

    def __init__(self) -> None:
        """Create an empty store."""
        self._ids: list[str] = []
        self._matrix: np.ndarray | None = None

    def __len__(self) -> int:
        """Return how many vectors are indexed."""
        return len(self._ids)

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        """Index vectors against their ids.

        Args:
            ids: One identifier per row of ``vectors``.
            vectors: Unit row vectors.

        Raises:
            VectorStoreError: If the counts disagree or a vector is not unit
                length.
        """
        matrix = _check_normalised(vectors)
        if len(ids) != matrix.shape[0]:
            raise VectorStoreError(f"{len(ids)} ids for {matrix.shape[0]} vectors")
        if self._matrix is None:
            self._ids, self._matrix = list(ids), matrix
        else:
            if matrix.shape[1] != self._matrix.shape[1]:
                raise VectorStoreError(
                    f"cannot add {matrix.shape[1]}-dim vectors to a "
                    f"{self._matrix.shape[1]}-dim index"
                )
            self._ids.extend(ids)
            self._matrix = np.vstack([self._matrix, matrix])

    def search(self, vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Return the nearest entries by inner product.

        Args:
            vector: A single query vector.
            top_k: How many results to return.

        Returns:
            ``(chunk_id, score)`` best first. Ties break on chunk id, so the
            ordering is deterministic rather than dependent on sort stability.

        Raises:
            VectorStoreError: If the store is empty or the dimension is wrong.
        """
        if self._matrix is None or not self._ids:
            raise VectorStoreError("the vector store is empty; build the index first")
        query = np.asarray(vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self._matrix.shape[1]:
            raise VectorStoreError(
                f"query has {query.shape[0]} dims, index has {self._matrix.shape[1]}"
            )
        # numpy 2.2.6 on this machine raises "divide by zero", "overflow" and
        # "invalid value" RuntimeWarnings from *any* float32 matmul, including
        # `np.random.normal(size=(52, 384)) @ its own first row` with no
        # project code involved. The BLAS path leaves FPU exception flags set
        # and numpy reports them. The result is finite and bit-identical
        # either way, verified against the same product computed outside the
        # suppressed block.
        #
        # So the warnings are silenced here and the invariant they would have
        # flagged is asserted instead: suppressing a warning without checking
        # the thing it warned about is how a real numerical fault gets missed.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            scores = self._matrix @ query
        if not np.isfinite(scores).all():
            raise VectorStoreError(
                "similarity scores contain non-finite values; the index or the query "
                "vector is corrupt"
            )
        order = sorted(range(len(self._ids)), key=lambda i: (-float(scores[i]), self._ids[i]))[
            : max(0, int(top_k))
        ]
        return [(self._ids[i], float(scores[i])) for i in order]

    def save(self, path: Path) -> None:
        """Persist the matrix and ids to a single ``.npz``.

        Args:
            path: Destination file.

        Raises:
            VectorStoreError: If there is nothing to save.
        """
        if self._matrix is None:
            raise VectorStoreError("nothing to save: the store is empty")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, ids=np.array(self._ids, dtype=object), matrix=self._matrix)
        logger.info("saved %d vectors to %s", len(self._ids), path)

    def load(self, path: Path) -> None:
        """Load a previously saved index.

        Args:
            path: The ``.npz`` written by :meth:`save`.

        Raises:
            VectorStoreError: If the file is absent.
        """
        if not path.is_file():
            raise VectorStoreError(f"no index at {path}; run `doculens build-index`")
        payload = np.load(path, allow_pickle=True)
        self._ids = [str(value) for value in payload["ids"]]
        self._matrix = np.asarray(payload["matrix"], dtype=np.float32)


class FaissStore:
    """A FAISS flat inner-product index."""

    name = "faiss"

    def __init__(self) -> None:
        """Create an empty store."""
        self._ids: list[str] = []
        self._index = None

    def __len__(self) -> int:
        """Return how many vectors are indexed."""
        return len(self._ids)

    @staticmethod
    def _faiss():
        """Import faiss, with an actionable message if it is absent.

        Returns:
            The ``faiss`` module.

        Raises:
            VectorStoreError: If faiss is not installed.
        """
        try:
            import faiss
        except ImportError as exc:
            raise VectorStoreError(
                "faiss is not installed. Either `pip install -e '.[ml]'`, or set "
                "rag.store: numpy, which is exact and needs no dependency."
            ) from exc
        return faiss

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        """Index vectors against their ids.

        Args:
            ids: One identifier per row.
            vectors: Unit row vectors.

        Raises:
            VectorStoreError: If the counts disagree or a vector is not unit
                length.
        """
        faiss = self._faiss()
        matrix = _check_normalised(vectors)
        if len(ids) != matrix.shape[0]:
            raise VectorStoreError(f"{len(ids)} ids for {matrix.shape[0]} vectors")
        if self._index is None:
            self._index = faiss.IndexFlatIP(matrix.shape[1])
        self._index.add(matrix)
        self._ids.extend(ids)

    def search(self, vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """Return the nearest entries by inner product.

        Args:
            vector: A single query vector.
            top_k: How many results to return.

        Returns:
            ``(chunk_id, score)`` best first.

        Raises:
            VectorStoreError: If the store is empty.
        """
        if self._index is None or not self._ids:
            raise VectorStoreError("the vector store is empty; build the index first")
        query = np.asarray(vector, dtype=np.float32).reshape(1, -1)
        wanted = min(max(0, int(top_k)), len(self._ids))
        if wanted == 0:
            return []
        scores, indices = self._index.search(query, wanted)
        return [
            (self._ids[int(i)], float(score))
            for score, i in zip(scores[0], indices[0], strict=True)
            if int(i) >= 0
        ]

    def save(self, path: Path) -> None:
        """Persist the index and its id list beside each other.

        Args:
            path: Destination for the FAISS index; ids go to ``<path>.ids.json``.

        Raises:
            VectorStoreError: If there is nothing to save.
        """
        faiss = self._faiss()
        if self._index is None:
            raise VectorStoreError("nothing to save: the store is empty")
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path))
        path.with_suffix(path.suffix + ".ids.json").write_text(
            json.dumps(self._ids), encoding="utf-8"
        )

    def load(self, path: Path) -> None:
        """Load a previously saved index.

        Args:
            path: The file written by :meth:`save`.

        Raises:
            VectorStoreError: If either the index or its id list is absent.
        """
        faiss = self._faiss()
        ids_path = path.with_suffix(path.suffix + ".ids.json")
        if not path.is_file() or not ids_path.is_file():
            raise VectorStoreError(f"no faiss index at {path}; run `doculens build-index`")
        self._index = faiss.read_index(str(path))
        self._ids = list(json.loads(ids_path.read_text(encoding="utf-8")))

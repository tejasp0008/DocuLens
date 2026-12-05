"""Turning text into vectors, behind a Protocol, chosen by config.

Two implementations, and the difference between them is the point:

:class:`SentenceTransformerEmbedder`
    A small multilingual sentence-transformers model. This is the shipped
    default and the only one whose numbers should be read as "dense
    retrieval". It needs the ``ml`` extra and a one-off model download.

:class:`TfidfEmbedder`
    TF-IDF reduced to a dense space by truncated SVD — classical latent
    semantic indexing. It exists so the whole test suite, and a clone with no
    extras and no network, can build an index and retrieve from it. It is
    deterministic given a seed.

**The fallback is not a quiet substitute for the model**, and that distinction
is enforced rather than documented: each embedder reports a ``name`` and a
``version``, both of which are written into the index manifest and onto every
results table. An LSA arm reported as "dense" would invite the reader to draw a
conclusion about neural retrieval from a word-count model.

Both are fitted on the corpus, so both are *transductive*: the TF-IDF
vocabulary and SVD basis come from the 52 clauses being indexed. That is fine
for a fixed corpus and is stated plainly because it would not be fine for a
growing one.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
"""Small multilingual model: 384 dimensions, ~915 MB on disk once cached."""

DEFAULT_SVD_DIMS = 128
"""Latent dimensions for the offline fallback. See :class:`TfidfEmbedder`."""


class EmbedderError(RuntimeError):
    """Raised when an embedder cannot be built or used."""


@runtime_checkable
class Embedder(Protocol):
    """Structural type of a text embedder.

    Implementations must produce L2-normalised row vectors, so that an inner
    product is a cosine similarity and every vector store can assume the same
    metric.
    """

    name: str

    def version(self) -> str:
        """Return a string identifying the model, for the index manifest."""
        ...

    def fit(self, texts: Sequence[str]) -> None:
        """Fit any corpus-dependent state. A no-op for a pretrained model."""
        ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts into an ``(n, dim)`` array of unit row vectors."""
        ...


def _normalise(matrix: np.ndarray) -> np.ndarray:
    """L2-normalise rows, leaving all-zero rows alone.

    A zero row happens when a query shares no vocabulary with the corpus,
    which is a legitimate "no match" rather than an error. Dividing by its
    norm would produce NaNs that then propagate silently into every score.

    Args:
        matrix: Row vectors.

    Returns:
        The normalised matrix, as float32.
    """
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class TfidfEmbedder:
    """Offline, deterministic embedder: TF-IDF followed by truncated SVD.

    This is latent semantic indexing, not a neural embedding, and the
    difference matters when reading a results table. It is here so that tests
    and a bare clone work with no download, and it is reported under its own
    name so nobody mistakes it for the model.
    """

    name = "tfidf_svd"

    def __init__(self, dims: int = DEFAULT_SVD_DIMS, seed: int = 42) -> None:
        """Initialise the embedder.

        Args:
            dims: Latent dimensions. Capped at fit time to one less than the
                number of documents, which is the most SVD can produce.
            seed: Seed for the randomised SVD solver, so an index build is
                reproducible.
        """
        self.dims = int(dims)
        self.seed = int(seed)
        self._vectoriser = None
        self._svd = None

    def version(self) -> str:
        """Return the fitted configuration, for the index manifest."""
        fitted = getattr(self._svd, "n_components", None)
        return f"tfidf+svd-arpack:dims={fitted or self.dims}:seed={self.seed}"

    def fit(self, texts: Sequence[str]) -> None:
        """Fit the TF-IDF vocabulary and the SVD basis on the corpus.

        Args:
            texts: The corpus texts.

        Raises:
            EmbedderError: If the corpus is empty.
        """
        if not texts:
            raise EmbedderError("cannot fit an embedder on an empty corpus")
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectoriser = TfidfVectorizer(
            lowercase=True,
            sublinear_tf=True,
            # Unigrams and bigrams: the corpus is short and phrases like
            # "waiting period" and "sum insured" carry most of the signal.
            ngram_range=(1, 2),
            min_df=1,
        )
        counts = self._vectoriser.fit_transform(texts)
        dims = max(1, min(self.dims, counts.shape[1] - 1, len(texts) - 1))
        # arpack, not the default randomized solver. Both reach the same
        # 0.9875 explained variance on this corpus, but the randomized range
        # finder emits "divide by zero", "overflow" and "invalid value"
        # RuntimeWarnings from its power iterations on a matrix this sparse.
        # The output vectors are clean either way -- checked for NaN and inf --
        # but three spurious warnings on every index build is noise that would
        # hide a real one later, and arpack is deterministic as well as quiet.
        self._svd = TruncatedSVD(n_components=dims, algorithm="arpack", random_state=self.seed)
        self._svd.fit(counts)
        logger.info(
            "fitted %s on %d texts: %d terms -> %d latent dims",
            self.name,
            len(texts),
            counts.shape[1],
            dims,
        )

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts with the fitted vocabulary and basis.

        Args:
            texts: Texts to embed.

        Returns:
            Unit row vectors.

        Raises:
            EmbedderError: If called before :meth:`fit`.
        """
        if self._vectoriser is None or self._svd is None:
            raise EmbedderError(f"{self.name} must be fitted before encoding")
        if not texts:
            return np.zeros((0, int(self._svd.n_components)), dtype=np.float32)
        return _normalise(self._svd.transform(self._vectoriser.transform(texts)))


class SentenceTransformerEmbedder:
    """A sentence-transformers model, needing the ``ml`` extra.

    Pretrained, so :meth:`fit` does nothing: the vectors do not depend on the
    corpus, which is what makes this the one that would still work if the
    corpus grew.
    """

    name = "sentence_transformers"

    def __init__(self, model: str = DEFAULT_MODEL, batch_size: int = 32) -> None:
        """Note the model to load, without loading it yet.

        Loading is deferred so that constructing a retriever, listing config
        or running a test that never embeds anything does not pull a model
        into memory or trigger a download.

        Args:
            model: Model identifier.
            batch_size: Encode batch size.
        """
        self.model = model
        self.batch_size = int(batch_size)
        self._encoder = None

    def _load(self):
        """Load the model on first use.

        Returns:
            The loaded ``SentenceTransformer``.

        Raises:
            EmbedderError: If the optional dependency is missing.
        """
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbedderError(
                    "sentence-transformers is not installed. Either "
                    "`pip install -e '.[ml]'`, or set rag.embedder: tfidf to use the "
                    "offline fallback, which needs no download."
                ) from exc
            logger.info("loading embedding model %s", self.model)
            self._encoder = SentenceTransformer(self.model)
        return self._encoder

    def version(self) -> str:
        """Return the model identifier, for the index manifest."""
        return f"sentence-transformers:{self.model}"

    def fit(self, texts: Sequence[str]) -> None:
        """Do nothing: the model is pretrained.

        Args:
            texts: Ignored.
        """
        del texts

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts with the model.

        Args:
            texts: Texts to embed.

        Returns:
            Unit row vectors.
        """
        encoder = self._load()
        if not texts:
            dim = encoder.get_sentence_embedding_dimension()
            return np.zeros((0, dim), dtype=np.float32)
        vectors = encoder.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return _normalise(vectors)

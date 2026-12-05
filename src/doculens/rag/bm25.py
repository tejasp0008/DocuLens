"""BM25 Okapi over the clause corpus, implemented here rather than installed.

Forty lines against a dependency: the formula is fixed, the corpus is 52 short
documents, and `rank_bm25` would add a package whose version would then have to
be pinned and audited for a function this project can state exactly. Writing it
out also means the tokenisation is visible and shared with nothing else, which
matters because BM25's behaviour is mostly its tokeniser.

Defaults are the standard ``k1=1.5``, ``b=0.75``. They are config-exposed but
**not tuned**: with 52 documents, tuning two more parameters on 100-odd queries
would fit the eval set rather than improve retrieval, and the fusion weights are
already the thing being tuned on dev.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Sequence

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


def tokenise(text: str) -> list[str]:
    """Split text into lowercase alphanumeric tokens.

    No stemming and no stop-word list. Both were considered and left out: the
    corpus is legal prose where "shall" and "not" carry meaning, and a stemmer
    would collapse "insured" and "insurer" — two different parties — into one
    token.

    Args:
        text: Text to tokenise.

    Returns:
        The tokens, in order.
    """
    return _TOKEN.findall(text.lower())


class BM25:
    """BM25 Okapi scoring over a fixed set of documents."""

    name = "bm25"

    def __init__(self, k1: float = DEFAULT_K1, b: float = DEFAULT_B) -> None:
        """Initialise with the standard parameters.

        Args:
            k1: Term-frequency saturation.
            b: Length normalisation, 0 for none and 1 for full.
        """
        self.k1 = float(k1)
        self.b = float(b)
        self._ids: list[str] = []
        self._tokens: list[list[str]] = []
        self._freqs: list[Counter[str]] = []
        self._idf: dict[str, float] = {}
        self._avg_len = 0.0

    def __len__(self) -> int:
        """Return how many documents are indexed."""
        return len(self._ids)

    def fit(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        """Index documents and compute inverse document frequencies.

        Args:
            ids: One identifier per text.
            texts: The document texts.

        Raises:
            ValueError: If the counts disagree or there is nothing to index.
        """
        if len(ids) != len(texts):
            raise ValueError(f"{len(ids)} ids for {len(texts)} texts")
        if not ids:
            raise ValueError("cannot fit BM25 on an empty corpus")
        self._ids = list(ids)
        self._tokens = [tokenise(text) for text in texts]
        self._freqs = [Counter(tokens) for tokens in self._tokens]
        self._avg_len = sum(len(tokens) for tokens in self._tokens) / len(self._tokens)
        n = len(self._tokens)
        document_freq: Counter[str] = Counter()
        for tokens in self._tokens:
            document_freq.update(set(tokens))
        # Robertson/Sparck-Jones idf with the +0.5 smoothing, floored at zero.
        # Without the floor, a term in more than half the documents scores
        # negative and adding it to a query would *lower* a document's rank.
        self._idf = {
            term: max(0.0, math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)))
            for term, freq in document_freq.items()
        }
        logger.info("fitted BM25 on %d documents, %d distinct terms", n, len(self._idf))

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        """Score every document against ``query`` and return the best.

        Args:
            query: Natural-language query.
            top_k: How many results to return.

        Returns:
            ``(doc_id, score)`` best first, ties broken on id for determinism.
            Documents scoring zero are included only if ``top_k`` demands them,
            so a query matching nothing still returns a stable list.

        Raises:
            ValueError: If called before :meth:`fit`.
        """
        if not self._ids:
            raise ValueError("BM25 must be fitted before searching")
        terms = tokenise(query)
        scores = [0.0] * len(self._ids)
        for index, freqs in enumerate(self._freqs):
            length = len(self._tokens[index])
            total = 0.0
            for term in terms:
                frequency = freqs.get(term, 0)
                if not frequency:
                    continue
                idf = self._idf.get(term, 0.0)
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * length / (self._avg_len or 1.0)
                )
                total += idf * frequency * (self.k1 + 1.0) / denominator
            scores[index] = total
        order = sorted(range(len(self._ids)), key=lambda i: (-scores[i], self._ids[i]))
        return [(self._ids[i], scores[i]) for i in order[: max(0, int(top_k))]]

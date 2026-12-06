"""Deciding whether retrieval actually found supporting evidence.

The agent workflow needs to escalate when there is no supporting rule, so something has
to answer "did this query find anything, or did it just find the nearest of 52
clauses?" Retrieval always returns a top result; it has no notion of *nothing
matched*.

**The fused hybrid score cannot answer it, and that is measured rather than
assumed.** Reciprocal rank fusion discards magnitude and keeps ranks, so the
top-1 fused score is nearly constant: across 146 queries it spans 0.1364 to
0.1818, with answerable queries at a median of 0.1780 and out-of-corpus
queries at 0.1611. Thresholding that separates almost nothing — the best
single cut on the dev split left 32.8% of answerable queries unsupported and
still admitted 13.3% of unanswerable ones.

So support is decided from the **underlying** signals instead:

``min_dense_similarity``
    A cosine floor on the best dense hit. Comparable across corpora, because
    it is a normalised inner product rather than a sum of idf terms.

``min_bm25_terms``
    How many of the query's informative terms appear in the top chunk at all.
    A dense model will happily return something for a question about mutual
    funds; requiring that the passage share vocabulary with the question is a
    cheap, independent check.

Both must hold. Thresholds were chosen on the dev split alone and the figures
are in docs/DESIGN_DECISIONS.md, including the part that matters: **the gate misses a third of
genuinely answerable queries, and its misses concentrate in the queries that
share least vocabulary with their clause** — the ones retrieval already finds
hardest. It is tuned for a safety gate, where a missed support causes an
unnecessary escalation and a false support lets a decision proceed on no
evidence.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from doculens.rag.bm25 import tokenise

logger = logging.getLogger(__name__)

DEFAULT_MIN_DENSE = 0.45
"""Cosine floor, chosen on dev. See docs/DESIGN_DECISIONS.md for the grid."""

DEFAULT_MIN_BM25_TERMS = 2
"""Informative query terms the top chunk must contain, chosen on dev."""


def idf_weights(texts: Sequence[str]) -> dict[str, float]:
    """Return smoothed IDF over a corpus, for weighting lexical overlap.

    Args:
        texts: The corpus documents.

    Returns:
        ``token -> idf``. Tokens absent from the corpus are not present, and
        callers treat a missing token as carrying no weight: a query word that
        appears nowhere in the corpus cannot be evidence of leakage from it.
    """
    from collections import Counter

    from doculens.rag.bm25 import tokenise

    n = len(texts)
    document_freq: Counter[str] = Counter()
    for text in texts:
        document_freq.update(set(tokenise(text)))
    import math

    return {term: math.log(1.0 + n / freq) for term, freq in document_freq.items()}


def lexical_overlap(query: str, text: str, idf: Mapping[str, float]) -> float:
    """Return the IDF-weighted share of a query's content present in ``text``.

    Common words contribute almost nothing, so this measures how much of the
    *informative* mass of a query the passage already contains. A query that
    quietly reuses its clause's distinctive vocabulary scores high here even
    when no five-word span is shared.

    Args:
        query: The query.
        text: The passage to compare against.
        idf: IDF weights from :func:`idf_weights`.

    Returns:
        A value in ``[0, 1]``. Zero when the query has no corpus vocabulary at
        all, which is the honest reading of "nothing to leak".
    """
    from doculens.rag.bm25 import tokenise

    query_terms = set(tokenise(query))
    if not query_terms:
        return 0.0
    total = sum(idf.get(term, 0.0) for term in query_terms)
    if total <= 0.0:
        return 0.0
    present = set(tokenise(text))
    matched = sum(idf.get(term, 0.0) for term in query_terms & present)
    return matched / total


@dataclass(frozen=True)
class SupportDecision:
    """Why a query was or was not considered supported.

    Attributes:
        supported: The verdict.
        dense_similarity: Best dense cosine seen for this query.
        bm25_terms: Informative query terms present in the top chunk.
        reason: Short explanation, for a log line or an escalation note.
    """

    supported: bool
    dense_similarity: float
    bm25_terms: int
    reason: str


@dataclass(frozen=True)
class SupportPolicy:
    """The configured support gate.

    Attributes:
        enabled: When false every result is reported as supported, which is
            the behaviour of a pipeline with no gate at all.
        min_dense_similarity: Cosine floor on the best dense hit.
        min_bm25_terms: Informative query terms the top chunk must share.
    """

    enabled: bool = True
    min_dense_similarity: float = DEFAULT_MIN_DENSE
    min_bm25_terms: int = DEFAULT_MIN_BM25_TERMS

    def informative_terms(self, query: str, idf: Mapping[str, float]) -> set[str]:
        """Return the query terms that carry corpus weight.

        A term absent from the corpus has no idf entry and is dropped: a
        question about mutual funds should not be credited for the word
        "funds" appearing nowhere in the policy wording.

        Args:
            query: The query.
            idf: Corpus IDF weights.

        Returns:
            The informative terms.
        """
        return {term for term in tokenise(query) if idf.get(term, 0.0) > 0.0}

    def decide(
        self,
        query: str,
        top_text: str,
        dense_similarity: float,
        idf: Mapping[str, float],
    ) -> SupportDecision:
        """Judge whether retrieval found supporting evidence.

        Args:
            query: The query.
            top_text: Indexed text of the best-ranked chunk.
            dense_similarity: Best dense cosine for this query.
            idf: Corpus IDF weights.

        Returns:
            The decision, carrying both signals so an escalation can say why.
        """
        terms = self.informative_terms(query, idf)
        shared = len(terms & set(tokenise(top_text)))
        if not self.enabled:
            return SupportDecision(True, dense_similarity, shared, "support gate disabled")
        dense_ok = dense_similarity >= self.min_dense_similarity
        terms_ok = shared >= self.min_bm25_terms
        if dense_ok and terms_ok:
            reason = (
                f"dense {dense_similarity:.3f} >= {self.min_dense_similarity:.3f} "
                f"and {shared} shared term(s) >= {self.min_bm25_terms}"
            )
            return SupportDecision(True, dense_similarity, shared, reason)
        failed = []
        if not dense_ok:
            failed.append(f"dense {dense_similarity:.3f} < {self.min_dense_similarity:.3f}")
        if not terms_ok:
            failed.append(f"only {shared} shared term(s) < {self.min_bm25_terms}")
        return SupportDecision(False, dense_similarity, shared, "; ".join(failed))


def evaluate_gate(
    answerable: Sequence[SupportDecision],
    unanswerable: Sequence[SupportDecision],
) -> dict[str, float]:
    """Score a gate's two error rates.

    Args:
        answerable: Decisions for queries the corpus can answer.
        unanswerable: Decisions for out-of-corpus queries.

    Returns:
        ``missed_support_rate`` (answerable queries wrongly gated out, the
        safe error) and ``false_support_rate`` (unanswerable queries wrongly
        admitted, the unsafe one), with both counts.
    """
    missed = sum(1 for d in answerable if not d.supported)
    false = sum(1 for d in unanswerable if d.supported)
    return {
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "missed_support_rate": missed / len(answerable) if answerable else 0.0,
        "false_support_rate": false / len(unanswerable) if unanswerable else 0.0,
        "n_missed": missed,
        "n_false": false,
    }

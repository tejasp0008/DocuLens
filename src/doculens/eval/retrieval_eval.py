"""Scoring retrieval against the labelled query set.

**Read this before reading any number this module produces.** The clause
corpus and the query set are both synthetic and both written by the same
author, in the same sitting, with the clauses in view. That is the strongest
caveat on any figure here, and it cuts in a specific direction: a query written
while looking at the clause it is meant to find will share that clause's
framing even when the author is deliberately paraphrasing. So these numbers are
an **optimistic** estimate of retrieval over real policy wordings against real
claim-handler questions, and the gap is not quantified because quantifying it
would need a corpus and queries this project does not have.

Three mitigations are in place, and none of them closes that gap:

- Every query is phrased as the *issue* a handler faces, never as a restatement
  of the clause. Checked mechanically: no query shares a five-word span with
  any clause it is labelled against.
- The clause id is excluded from the indexed text, so a lexical retriever
  cannot win by matching an identifier the query happens to contain.
- Queries are split into dev and test **before** any tuning, fusion settings
  are chosen on dev alone, and test is scored once.

Metrics are the standard three. Recall@k is the share of a query's relevant
clauses that appear in the top k, which for a single-clause query is simply
whether it was found. Precision@k divides by k, so on single-clause queries it
is capped at 1/k by construction and is only interesting on the multi-clause
ones -- it is reported rather than hidden, with that cap stated. MRR uses the
rank of the *first* relevant clause.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from doculens.rag.support import idf_weights, lexical_overlap

logger = logging.getLogger(__name__)

QUERY_COLUMNS = ("query_id", "query", "clause_ids", "n_relevant", "kind", "split")
"""Columns of ``data/retrieval/queries.csv``."""

DEFAULT_KS = (1, 3, 5, 10)
"""Cut-offs reported for every retriever."""


class RetrievalEvalError(RuntimeError):
    """Raised when the evaluation cannot be set up."""


def load_queries(path: Path, split: str | None = None) -> pd.DataFrame:
    """Load the labelled query set.

    Args:
        path: Path to ``queries.csv``.
        split: Keep only ``dev`` or ``test``, or ``None`` for both.

    Returns:
        The queries, with ``relevant`` as a tuple of clause ids.

    Raises:
        RetrievalEvalError: If the file is missing, malformed or empty after
            filtering.
    """
    if not path.is_file():
        raise RetrievalEvalError(f"no query set at {path}")
    frame = pd.read_csv(path)
    missing = set(QUERY_COLUMNS) - set(frame.columns)
    if missing:
        raise RetrievalEvalError(f"query set is missing columns {sorted(missing)}")
    frame["relevant"] = frame["clause_ids"].astype(str).map(lambda v: tuple(v.split(";")))
    stated = frame["n_relevant"].astype(int)
    actual = frame["relevant"].map(len)
    if not (stated == actual).all():
        bad = frame.loc[stated != actual, "query_id"].tolist()
        raise RetrievalEvalError(f"n_relevant disagrees with clause_ids for {bad}")
    if split is not None:
        frame = frame[frame["split"] == split]
    if frame.empty:
        raise RetrievalEvalError(f"no queries left for split={split!r}")
    return frame.reset_index(drop=True)


def check_coverage(queries: pd.DataFrame, clause_ids: Sequence[str]) -> None:
    """Fail if the query set does not cover every clause.

    docs/DESIGN_DECISIONS.md requires this: seven of the 52 clauses are referenced by rules, and
    an eval built from those alone would measure retrieval over 13% of the
    corpus and report it as retrieval quality.

    Args:
        queries: The loaded query set.
        clause_ids: Every clause id in the corpus.

    Raises:
        RetrievalEvalError: If any clause has no query, or any query names a
            clause that does not exist.
    """
    covered: set[str] = set()
    for relevant in queries["relevant"]:
        covered.update(relevant)
    known = set(clause_ids)
    uncovered, unknown = sorted(known - covered), sorted(covered - known)
    problems = []
    if uncovered:
        problems.append(f"{len(uncovered)} clause(s) have no query: {uncovered}")
    if unknown:
        problems.append(f"query set names unknown clause(s): {unknown}")
    if problems:
        raise RetrievalEvalError("; ".join(problems))


def score_query(retrieved: Sequence[str], relevant: Sequence[str], ks: Sequence[int]) -> dict:
    """Score one query's ranking.

    Args:
        retrieved: Clause ids returned, best first.
        relevant: Clause ids that should have been returned.
        ks: Cut-offs to report.

    Returns:
        A row of metrics, including the rank of the first relevant hit
        (``None`` when nothing relevant was retrieved at all).
    """
    wanted = set(relevant)
    row: dict[str, object] = {}
    for k in ks:
        top = retrieved[:k]
        hits = sum(1 for chunk_id in top if chunk_id in wanted)
        row[f"recall@{k}"] = hits / len(wanted) if wanted else 0.0
        row[f"precision@{k}"] = hits / k if k else 0.0
    first = next((i for i, chunk_id in enumerate(retrieved, start=1) if chunk_id in wanted), None)
    row["first_rank"] = first
    row["rr"] = 1.0 / first if first else 0.0
    return row


def evaluate_retriever(
    retriever,
    queries: pd.DataFrame,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    name: str | None = None,
) -> pd.DataFrame:
    """Run one retriever over every query and score each result.

    Args:
        retriever: Anything with ``search(query, top_k)``.
        queries: The loaded query set.
        ks: Cut-offs to report.
        name: Label for the ``retriever`` column, defaulting to the
            retriever's own ``name``.

    Returns:
        One long-format row per query.
    """
    depth = max(ks)
    label = name or getattr(retriever, "name", "unknown")
    rows = []
    for query in queries.itertuples(index=False):
        retrieved = [chunk.chunk_id for chunk in retriever.search(query.query, depth)]
        row = {
            "retriever": label,
            "query_id": query.query_id,
            "kind": query.kind,
            "split": query.split,
            "n_relevant": len(query.relevant),
            "retrieved_top": ";".join(retrieved[: max(ks)]),
        }
        row.update(score_query(retrieved, query.relevant, ks))
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame, by: Sequence[str] = ("retriever",)) -> pd.DataFrame:
    """Average the per-query metrics.

    Args:
        results: Long-format rows from :func:`evaluate_retriever`.
        by: Columns to group by.

    Returns:
        One row per group, carrying ``n_queries`` so no figure is ever quoted
        without its sample size.
    """
    if results.empty:
        return pd.DataFrame(columns=[*by, "n_queries"])
    metrics = [c for c in results.columns if c.startswith(("recall@", "precision@"))]
    grouped = results.groupby(list(by), dropna=False)
    table = grouped[metrics + ["rr"]].mean().reset_index()
    table = table.rename(columns={"rr": "mrr"})
    table["n_queries"] = grouped.size().reset_index(drop=True)
    ordered = [*by, "n_queries", *metrics, "mrr"]
    return table[ordered]


def tune_fusion(
    index,
    config,
    queries: pd.DataFrame,
    grid: Mapping[str, Sequence[float]],
    *,
    metric: str = "recall@5",
) -> tuple[dict, pd.DataFrame]:
    """Search fusion settings on the dev split and return the best.

    Args:
        index: A built :class:`~doculens.rag.index.RetrievalIndex`.
        config: Validated configuration, used as the base for each candidate.
        queries: **Dev** queries only. Passing test queries here would be the
            whole point of the split, lost.
        grid: ``parameter -> values`` over ``rrf_k``, ``bm25_weight``,
            ``dense_weight`` and ``candidates``.
        metric: Which averaged metric to maximise.

    Returns:
        ``(best settings, the full grid of results)``.

    Raises:
        RetrievalEvalError: If the queries are not all from the dev split.
    """
    import dataclasses
    import itertools

    splits = set(queries["split"].unique())
    if splits != {"dev"}:
        raise RetrievalEvalError(
            f"fusion must be tuned on dev only, got splits {sorted(splits)}; "
            "tuning on test would make the reported number meaningless"
        )
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[key] for key in keys)):
        candidate = dict(zip(keys, values, strict=True))
        rag = dataclasses.replace(
            config.rag,
            rrf_k=float(candidate.get("rrf_k", config.rag.rrf_k)),
            candidates=int(candidate.get("candidates", config.rag.candidates)),
            bm25_weight=float(candidate.get("bm25_weight", config.rag.bm25_weight)),
            dense_weight=float(candidate.get("dense_weight", config.rag.dense_weight)),
        )
        trial = dataclasses.replace(config, rag=rag)
        scored = evaluate_retriever(index.retriever(trial, "hybrid"), queries)
        summary = summarise(scored).iloc[0]
        rows.append({**candidate, metric: float(summary[metric]), "mrr": float(summary["mrr"])})
    table = pd.DataFrame(rows).sort_values([metric, "mrr"], ascending=False).reset_index(drop=True)
    best = {key: table.iloc[0][key] for key in keys}
    logger.info("tuned fusion on %d dev queries: best %s", len(queries), best)
    return best, table


# --------------------------------------------------------------- leakage


def leakage_table(queries: pd.DataFrame, chunks: Mapping[str, object]) -> pd.DataFrame:
    """Measure each query's lexical overlap with its gold clause and the rest.

    Args:
        queries: The loaded query set.
        chunks: ``clause_id -> chunk``, each with ``indexed_text()``.

    Returns:
        One row per query with ``gold_overlap`` (the mean over its gold
        clauses), ``best_other_overlap`` (the highest over every non-gold
        clause) and ``margin`` between them.
    """
    texts = {cid: chunk.indexed_text() for cid, chunk in chunks.items()}  # type: ignore[attr-defined]
    idf = idf_weights(list(texts.values()))
    rows = []
    for query in queries.itertuples(index=False):
        gold = list(query.relevant)
        gold_scores = [
            lexical_overlap(query.query, texts[cid], idf) for cid in gold if cid in texts
        ]
        other = [
            lexical_overlap(query.query, text, idf)
            for cid, text in texts.items()
            if cid not in set(gold)
        ]
        best_gold = sum(gold_scores) / len(gold_scores) if gold_scores else 0.0
        best_other = max(other) if other else 0.0
        rows.append(
            {
                "query_id": query.query_id,
                "split": query.split,
                "kind": query.kind,
                "gold_overlap": best_gold,
                "best_other_overlap": best_other,
                "margin": best_gold - best_other,
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------ paired significance


def paired_bootstrap(
    results: pd.DataFrame,
    metric: str,
    left: str,
    right: str,
    *,
    iterations: int = 10_000,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Bootstrap a confidence interval for one retriever's lead over another.

    **Paired, and resampling queries rather than observations.** The three
    retrievers answer the same queries, so their scores are correlated: an
    unpaired interval would be far wider than the evidence warrants and would
    call nothing separable. Resampling whole queries with replacement keeps
    the pairing and is the right unit, because a query is the independent
    thing here, not a (query, retriever) cell.

    Args:
        results: Long-format rows carrying ``query_id``, ``retriever`` and the
            metric column.
        metric: Column to compare, e.g. ``recall@5`` or ``rr``.
        left: Retriever whose lead is measured.
        right: Retriever compared against.
        iterations: Bootstrap resamples.
        seed: Resampling seed, so an interval is reproducible.
        confidence: Interval width.

    Returns:
        ``{"mean", "low", "high", "n_queries", "p_positive"}``. The interval
        excluding zero is what "separable" means here.

    Raises:
        RetrievalEvalError: If the two retrievers do not cover the same
            queries, which would silently unpair the comparison.
    """
    import numpy as np

    wide = results.pivot_table(index="query_id", columns="retriever", values=metric)
    for name in (left, right):
        if name not in wide.columns:
            raise RetrievalEvalError(f"no rows for retriever {name!r}")
    paired = wide[[left, right]].dropna()
    if len(paired) != len(wide):
        raise RetrievalEvalError(
            f"{left} and {right} do not answer the same queries "
            f"({len(paired)} paired of {len(wide)}); the comparison would be unpaired"
        )
    differences = (paired[left] - paired[right]).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    n = len(differences)
    draws = rng.integers(0, n, size=(iterations, n))
    means = differences[draws].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return {
        "metric": metric,
        "left": left,
        "right": right,
        "mean": float(differences.mean()),
        "low": float(np.quantile(means, tail)),
        "high": float(np.quantile(means, 1.0 - tail)),
        "n_queries": int(n),
        "p_positive": float((means > 0).mean()),
    }


def significance_table(
    results: pd.DataFrame,
    metrics: Sequence[str] = ("recall@5", "rr"),
    *,
    iterations: int = 10_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Bootstrap every pairwise difference and mark which are separable.

    Args:
        results: Long-format rows for the split being reported.
        metrics: Metric columns to compare.
        iterations: Bootstrap resamples.
        seed: Resampling seed.

    Returns:
        One row per (metric, pair), with the interval and a ``separable``
        flag that is true only when the interval excludes zero.
    """
    import itertools

    names = sorted(results["retriever"].unique())
    rows = []
    for metric in metrics:
        for left, right in itertools.combinations(names, 2):
            row = paired_bootstrap(results, metric, left, right, iterations=iterations, seed=seed)
            row["separable"] = bool(row["low"] > 0.0 or row["high"] < 0.0)
            rows.append(row)
    return pd.DataFrame(rows)

"""Scoring field extraction against the generator's supervision.

Input is the transcripts ``eval-ocr`` already stored, so an extraction
evaluation calls no OCR engine. That is what makes it cheap enough to run
across every OCR source: the same 18 test documents under all 16 capture
conditions, read by four engine-and-preprocessing combinations, are already on
disk as text.

**What the three headline numbers mean here**, because "precision" and
"recall" are ambiguous for a task where the ground truth lists every field:

Every document's ``<doc_id>.json`` carries a value for every key in its
schema, so there is no such thing as a field that legitimately has no answer.
That fixes the denominators:

- *answered* -- the extractor returned a non-null value.
- **precision** = correct / answered. "When it committed to an answer, how
  often was it right?"
- **recall** = correct / all ground-truth fields. With every field present in
  the truth this is also plain accuracy, and it is the number that says how
  much of the document was actually recovered.
- **F1** -- their harmonic mean, which is the one figure that moves when an
  extractor buys precision by declining to answer.

An extractor that answers nothing scores precision 0 by convention here (not
1), because a precision of 1.0 over zero answers reads as perfection and is
the opposite.

**Hallucination rate** is defined against the transcript, never against the
ground truth: the share of answered fields whose value does not occur in the
OCR text the extractor was given. A value can be *wrong* without being
hallucinated -- OCR misread it -- and the two failures need different fixes,
so they are counted separately. Grounding is decided by
:func:`~doculens.extraction.base.find_span`, which is code searching the real
transcript rather than the extractor reporting on itself.

**Exact match is the headline, with a normalised match beside it.** Exact
equality after stripping is strict about the thing this corpus is most
sensitive to -- a lost decimal point turns an amount into a different amount --
and the whitespace-and-case variant is reported next to it so that pure
spacing noise can be told apart from a real misread.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from doculens.config import Config
from doculens.extraction.base import (
    ExtractionError,
    ExtractionRequest,
    ExtractionResult,
    FieldExtractor,
)
from doculens.extraction.schemas import check_against_truth, field_keys

logger = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")

LONG_COLUMNS = (
    "doc_id",
    "doc_type",
    "split",
    "degradation",
    "level",
    "ocr_source",
    "extractor",
    "model",
    "schema_mode",
    "field_key",
    "truth_value",
    "predicted_value",
    "answered",
    "exact",
    "normalised",
    "grounded",
    "hallucinated",
    "confidence",
)
"""Tidy long-format columns, one row per (document, condition, source, field)."""


class EvaluationError(RuntimeError):
    """Raised when an evaluation cannot be set up, as opposed to scoring badly."""


def normalise_value(value: str) -> str:
    """Collapse whitespace and case for the lenient match.

    Nothing here touches a digit, a letter or a decimal point: the point is to
    forgive OCR spacing, not to forgive a different value.

    Args:
        value: The value to normalise.

    Returns:
        The normalised value.
    """
    return _WHITESPACE.sub(" ", value).strip().casefold()


def load_truth(
    config: Config,
    manifest: pd.DataFrame | None = None,
) -> dict[str, dict[str, object]]:
    """Load every document's ground-truth fields.

    Two sources, because the five layouts do not all live in one place. The
    standalone corpus keeps its supervision in ``data/clean``; bundle
    documents keep theirs beside the page, and a manifest naming them in a
    ``json`` column is how those are found.

    Args:
        config: Validated configuration.
        manifest: A manifest carrying a ``json`` column, for bundle
            documents. ``None`` reads the standalone corpus.

    Returns:
        ``doc_id -> {"doc_type": ..., "fields": {...}}``.

    Raises:
        EvaluationError: If no supervision files exist.
    """
    truth: dict[str, dict[str, object]] = {}
    if manifest is not None and "json" in manifest.columns:
        paths = [config.paths.root / str(value) for value in manifest["json"].dropna().unique()]
    else:
        paths = sorted(config.paths.clean_dir.glob("*.json"))
    for path in paths:
        if not path.is_file():
            logger.warning("no supervision at %s", path)
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        truth[str(record["doc_id"])] = {
            "doc_type": str(record["doc_type"]),
            "fields": dict(record["fields"]),
        }
    if not truth:
        raise EvaluationError(
            f"no ground-truth JSON found; looked in "
            f"{config.paths.clean_dir if manifest is None else 'the manifest json column'}"
        )
    by_type: dict[str, set[str]] = {}
    for record in truth.values():
        by_type.setdefault(str(record["doc_type"]), set()).update(record["fields"])  # type: ignore[arg-type]
    check_against_truth(by_type)
    return truth


def select_transcripts(
    transcripts: pd.DataFrame,
    truth: Mapping[str, Mapping[str, object]],
    manifest: pd.DataFrame,
    *,
    split: str = "test",
    ocr_sources: Sequence[str] | None = None,
    doc_limit: int | None = None,
) -> pd.DataFrame:
    """Narrow stored transcripts to the ones to score.

    Args:
        transcripts: Everything :class:`TranscriptStore` loaded.
        truth: Ground truth, used to drop any document without supervision.
        manifest: The clean manifest, for the split and document type.
        split: Which split to score.
        ocr_sources: Methods to keep, or ``None`` for all present.
        doc_limit: Keep only the first N documents, sorted, for a quick run.

    Returns:
        The selected rows, with ``doc_type`` and ``split`` attached.

    Raises:
        EvaluationError: If nothing survives the selection.
    """
    if transcripts.empty:
        raise EvaluationError(
            "no stored OCR transcripts found; run `doculens eval-ocr` first so "
            "extraction has text to read"
        )
    meta = manifest[["doc_id", "doc_type", "split"]].astype({"doc_id": str})
    frame = transcripts.merge(meta, on="doc_id", how="inner")
    frame = frame[(frame["split"] == split) & (frame["status"] == "ok")]
    frame = frame[frame["doc_id"].isin(set(truth))]
    if ocr_sources:
        wanted = set(ocr_sources)
        unknown = wanted - set(frame["method"].unique())
        if unknown:
            raise EvaluationError(
                f"no transcripts for ocr source(s) {sorted(unknown)}; "
                f"available: {sorted(frame['method'].unique())}"
            )
        frame = frame[frame["method"].isin(wanted)]
    if doc_limit is not None:
        keep = sorted(frame["doc_id"].unique())[: max(1, int(doc_limit))]
        frame = frame[frame["doc_id"].isin(set(keep))]
    if frame.empty:
        raise EvaluationError(f"no transcripts left to score for split {split!r}")
    return frame.sort_values(["doc_id", "degradation", "level", "method"]).reset_index(drop=True)


def sample_transcripts(
    selected: pd.DataFrame,
    sample_size: int,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Draw a fixed, deterministic, stratified sample of transcripts.

    An LLM arm cannot afford the 1152 transcripts the rules arm reads, and the
    obvious shortcut -- take the first N -- would spend the whole budget on the
    first two documents under every condition, which answers none of the three
    questions the evaluation is supposed to answer.

    So the draw is spread greedily across the three reporting dimensions at
    once: OCR source, capture condition, and document type. At each step it
    takes the candidate whose combination of those three has been seen least
    often so far, breaking ties with a seeded shuffle. The result covers every
    dimension coarsely rather than one of them well, which is the honest shape
    for a 30-call budget.

    It is still a **sample**. With a few calls per cell, no single cell
    supports a claim; the aggregate does, weakly. Callers label every table
    with the model and the sample size for that reason.

    Args:
        selected: Candidate transcripts from :func:`select_transcripts`.
        sample_size: How many transcripts to draw.
        seed: Shuffle seed, so the same sample is drawn every run.

    Returns:
        The sampled rows, sorted for stable reporting.
    """
    if sample_size >= len(selected):
        return selected
    pool = selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    seen_source: dict[str, int] = {}
    seen_condition: dict[tuple[str, int], int] = {}
    seen_type: dict[str, int] = {}
    picked: list[int] = []
    remaining = set(pool.index)
    while len(picked) < sample_size and remaining:
        best_index, best_cost = None, None
        for index in sorted(remaining):
            row = pool.loc[index]
            condition = (str(row["degradation"]), int(row["level"]))
            cost = (
                seen_source.get(str(row["method"]), 0),
                seen_condition.get(condition, 0),
                seen_type.get(str(row["doc_type"]), 0),
            )
            if best_cost is None or cost < best_cost:
                best_index, best_cost = index, cost
        row = pool.loc[best_index]
        seen_source[str(row["method"])] = seen_source.get(str(row["method"]), 0) + 1
        key = (str(row["degradation"]), int(row["level"]))
        seen_condition[key] = seen_condition.get(key, 0) + 1
        seen_type[str(row["doc_type"])] = seen_type.get(str(row["doc_type"]), 0) + 1
        picked.append(best_index)
        remaining.discard(best_index)
    return (
        pool.loc[picked]
        .sort_values(["doc_id", "degradation", "level", "method"])
        .reset_index(drop=True)
    )


def score_result(
    result: ExtractionResult,
    truth_fields: Mapping[str, str],
    row: Mapping[str, object],
) -> list[dict[str, object]]:
    """Turn one extraction into long-format rows, one per field.

    Args:
        result: What the extractor produced.
        truth_fields: Ground-truth values for this document.
        row: The transcript row, for the condition columns.

    Returns:
        One row per ground-truth field. A key the extractor invented in loose
        mode contributes an ``answered`` row with no truth value, so that
        inventing keys cannot quietly improve precision.
    """
    found = result.by_key()
    rows: list[dict[str, object]] = []
    for key in field_keys(result.doc_type):
        want = str(truth_fields.get(key, "") or "")
        field = found.get(key)
        got = field.value if field else None
        answered = got is not None
        exact = bool(answered and got.strip() == want.strip())
        normalised = bool(answered and normalise_value(got) == normalise_value(want))
        rows.append(
            {
                "doc_id": result.doc_id,
                "doc_type": result.doc_type,
                "split": str(row.get("split", "")),
                "degradation": str(row.get("degradation", "")),
                "level": int(row.get("level", 0)),
                "ocr_source": result.ocr_source,
                "extractor": result.extractor,
                "model": result.model,
                "schema_mode": result.schema_mode,
                "field_key": key,
                "truth_value": want,
                "predicted_value": got,
                "answered": answered,
                "exact": exact,
                "normalised": normalised,
                "grounded": bool(field.grounded) if field else False,
                "hallucinated": bool(field.hallucinated) if field else False,
                "confidence": float(field.confidence) if field else 0.0,
            }
        )
    # Keys the extractor invented: scored as answered-and-wrong, never ignored.
    for key, field in found.items():
        if key in truth_fields or field.value is None:
            continue
        rows.append(
            {
                "doc_id": result.doc_id,
                "doc_type": result.doc_type,
                "split": str(row.get("split", "")),
                "degradation": str(row.get("degradation", "")),
                "level": int(row.get("level", 0)),
                "ocr_source": result.ocr_source,
                "extractor": result.extractor,
                "model": result.model,
                "schema_mode": result.schema_mode,
                "field_key": key,
                "truth_value": "",
                "predicted_value": field.value,
                "answered": True,
                "exact": False,
                "normalised": False,
                "grounded": bool(field.grounded),
                "hallucinated": bool(field.hallucinated),
                "confidence": float(field.confidence),
            }
        )
    return rows


def evaluate(
    extractor: FieldExtractor,
    selected: pd.DataFrame,
    truth: Mapping[str, Mapping[str, object]],
    *,
    on_document: object = None,
) -> pd.DataFrame:
    """Run an extractor over selected transcripts and score every field.

    Args:
        extractor: The extractor to evaluate.
        selected: Output of :func:`select_transcripts`.
        truth: Ground truth by document id.
        on_document: Optional callable invoked after each transcript, for a
            progress bar.

    Returns:
        The long-format results.
    """
    rows: list[dict[str, object]] = []
    failures = 0
    for row in selected.itertuples(index=False):
        record = truth[str(row.doc_id)]
        request = ExtractionRequest(
            doc_id=str(row.doc_id),
            doc_type=str(record["doc_type"]),
            text=str(row.text),
            ocr_source=str(row.method),
        )
        try:
            result = extractor.extract(request)
        except ExtractionError as exc:
            # One document's provider rejection must not discard the other
            # twenty-nine. The failure is recorded as a document that answered
            # nothing, so it counts against recall and is visible in the
            # answer rate rather than vanishing from the denominator.
            failures += 1
            logger.warning("extraction failed, counted as unanswered: %s", exc)
            result = ExtractionResult(
                doc_id=str(row.doc_id),
                doc_type=str(record["doc_type"]),
                extractor=getattr(extractor, "name", "unknown"),
                ocr_source=str(row.method),
                schema_valid=False,
            )
        rows.extend(
            score_result(
                result,
                record["fields"],  # type: ignore[arg-type]
                {
                    "split": row.split,
                    "degradation": row.degradation,
                    "level": row.level,
                },
            )
        )
        if callable(on_document):
            on_document(result)
    if failures:
        logger.warning(
            "%d of %d extraction(s) failed outright and are scored as unanswered",
            failures,
            len(selected),
        )
    return pd.DataFrame(rows, columns=list(LONG_COLUMNS))


def _rates(frame: pd.DataFrame) -> pd.Series:
    """Compute the headline rates for one group.

    Args:
        frame: Long-format rows for a single group.

    Returns:
        A series carrying the counts and the derived rates.
    """
    total = len(frame)
    answered = int(frame["answered"].sum())
    correct = int(frame["exact"].sum())
    correct_norm = int(frame["normalised"].sum())
    hallucinated = int(frame["hallucinated"].sum())
    precision = (correct / answered) if answered else 0.0
    recall = (correct / total) if total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return pd.Series(
        {
            "n_fields": total,
            "n_answered": answered,
            "n_correct": correct,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "normalised_recall": (correct_norm / total) if total else 0.0,
            "answer_rate": (answered / total) if total else 0.0,
            "hallucination_rate": (hallucinated / answered) if answered else 0.0,
            "n_hallucinated": hallucinated,
        }
    )


def summarise(results: pd.DataFrame, by: Iterable[str]) -> pd.DataFrame:
    """Aggregate long-format results over the given grouping.

    Args:
        results: Long-format rows.
        by: Columns to group by.

    Returns:
        One row per group, with counts and rates.
    """
    keys = list(by)
    if results.empty:
        return pd.DataFrame(columns=[*keys, "n_fields", "precision", "recall", "f1"])
    grouped = results.groupby(keys, dropna=False).apply(_rates, include_groups=False)
    return grouped.reset_index()


def per_field(results: pd.DataFrame) -> pd.DataFrame:
    """Return the per-field breakdown, worst recall first.

    Args:
        results: Long-format rows.

    Returns:
        One row per field key.
    """
    table = summarise(results, ["doc_type", "field_key"])
    return table.sort_values("recall").reset_index(drop=True)


def write_results(config: Config, results: pd.DataFrame, label: str) -> dict[str, Path]:
    """Write the long format and its summaries beside the other results.

    Args:
        config: Validated configuration.
        results: Long-format rows.
        label: Suffix distinguishing this run, for example ``rules``.

    Returns:
        ``name -> path`` for everything written.
    """
    config.paths.results_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"__{label}" if label else ""
    written: dict[str, Path] = {}
    pieces = {
        "long": results,
        "by_source": summarise(results, ["extractor", "model", "ocr_source"]),
        "by_type": summarise(results, ["extractor", "model", "doc_type"]),
        "by_level": summarise(results, ["extractor", "model", "degradation", "level"]),
        "by_field": per_field(results),
    }
    for name, frame in pieces.items():
        path = config.paths.results_dir / f"extraction_{name}{suffix}.csv"
        frame.to_csv(path, index=False)
        written[name] = path
    return written

"""Comparing OCR engines on the same images, in the same long format.

The question this answers is the one ``docs/EXTENDING.md`` has been asserting
since v1: Tesseract is a classical recogniser that wants a clean binarised
page, while PaddleOCR was trained on photographs, so the preprocessing that
rescues one may damage the other. That is a 2x2 -- two engines, raw and
preprocessed -- and until now it was a prediction rather than a measurement.

Results are written to ``results/ocr_long.csv`` rather than into v1's
``results_long.csv``. Same schema, same ``groupby`` shape, extra columns for
engine and version; a separate file because ``results_long.csv`` is a committed
artefact that ``make all`` must keep reproducing byte for byte, and appending
rows from a different engine to it would make that claim untestable.

**Runtime is the reason this samples.** PaddleOCR takes about 6.8 s per page on
this machine against Tesseract's 0.4 s, and it already saturates every core, so
thread parallelism buys nothing. The whole test split across four methods is
over an hour of wall clock. The sample is therefore a fixed, deterministic
subset of test-split documents across *all* capture conditions, and the sample
size is carried in the output so no number here can be read as if it came from
the full split.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from doculens.config import Config
from doculens.data.corpus import read_image
from doculens.eval.metrics import normalise_text, score
from doculens.ocr.base import OCREngine

logger = logging.getLogger(__name__)

RESULT_COLUMNS = (
    "doc_id",
    "doc_type",
    "split",
    "degradation",
    "level",
    "method",
    "engine",
    "engine_version",
    "preprocessing",
    "cer",
    "wer",
    "field_accuracy",
    "n_fields",
    "n_fields_found",
    "mean_confidence",
    "runtime_ms",
    "preprocess_ms",
    "ocr_ms",
)
"""Column order of the OCR comparison table."""

RAW = "raw"
"""Value of the ``preprocessing`` column when no pipeline was applied."""


@dataclass(frozen=True)
class OcrMethod:
    """One engine-and-preprocessing combination to evaluate.

    Attributes:
        name: Method name as recorded in the results.
        engine: The OCR engine to read with.
        pipeline_name: Name of the DIP pipeline, or ``raw`` for none.
    """

    name: str
    engine: OCREngine
    pipeline_name: str = RAW


def field_accuracy(fields: dict[str, str], transcript: str, normalisation) -> tuple[int, int]:
    """Count how many ground-truth field values survive into the transcript.

    This is **not** extraction accuracy, and must not be reported as if it
    were. It asks a narrower question with no extractor in the way: of the
    values printed on the page, how many can still be found in what the engine
    read? A value that is not in the transcript cannot be extracted by anything
    downstream, so this is an upper bound on what Session 4 can achieve, and a
    fairer engine comparison than CER alone -- CER counts every character
    equally, while a claim stands or falls on a handful of identifiers.

    Matching is substring containment after the same normalisation the CER
    metric uses. That is deliberately generous: it credits an engine that
    recovered the value even if it mangled the surrounding layout.

    Args:
        fields: Ground-truth ``key -> value`` pairs for the document.
        transcript: What the engine read.
        normalisation: The configured text-normalisation settings.

    Returns:
        ``(found, total)`` over the non-empty ground-truth values.
    """
    haystack = normalise_text(transcript, normalisation)
    values = [value for value in fields.values() if value and value.strip()]
    found = sum(1 for value in values if normalise_text(value, normalisation) in haystack)
    return found, len(values)


def select_documents(manifest: pd.DataFrame, split: str, limit: int | None) -> list[str]:
    """Choose which documents to evaluate, deterministically.

    Args:
        manifest: The clean-corpus manifest.
        split: Split to draw from, normally ``test``.
        limit: Maximum documents, or ``None`` for all of them.

    Returns:
        Sorted document ids. Sorted rather than sampled so that re-running with
        the same limit evaluates the same documents.
    """
    ids = sorted(manifest.loc[manifest["split"] == split, "doc_id"].astype(str).unique())
    return ids if limit is None else ids[: max(1, int(limit))]


def evaluate_methods(
    config: Config,
    manifest: pd.DataFrame,
    methods: Sequence[OcrMethod],
    doc_ids: Sequence[str],
    show_progress: bool = True,
) -> pd.DataFrame:
    """Run every method over every selected image.

    Args:
        config: Validated configuration.
        manifest: The degraded-corpus manifest.
        methods: The methods to evaluate.
        doc_ids: Documents to include.
        show_progress: Whether to display a progress bar.

    Returns:
        The results, one row per (document, condition, method).
    """
    selected = manifest[manifest["doc_id"].isin(set(doc_ids))]
    if selected.empty:
        raise ValueError(f"no manifest rows for documents {list(doc_ids)[:5]}...")

    pipelines = {
        method.pipeline_name: config.build_pipeline(method.pipeline_name)
        for method in methods
        if method.pipeline_name != RAW
    }
    versions = {method.name: method.engine.version() for method in methods}
    ground_truth: dict[str, dict[str, str]] = {}
    rows: list[dict[str, object]] = []

    items = list(selected.itertuples(index=False))
    iterator = tqdm(items, desc="ocr comparison", unit="img") if show_progress else items
    for row in iterator:
        image = read_image(config.paths.root / row.image)
        reference = (config.paths.root / row.txt).read_text(encoding="utf-8")
        if row.doc_id not in ground_truth:
            ground_truth[row.doc_id] = _load_fields(config.paths.clean_dir / f"{row.doc_id}.json")
        fields = ground_truth[row.doc_id]

        for method in methods:
            started = time.perf_counter()
            if method.pipeline_name == RAW:
                processed = image
            else:
                processed = pipelines[method.pipeline_name](image)
            after_preprocess = time.perf_counter()
            result = method.engine.read_detailed(processed, include_words=True)
            after_ocr = time.perf_counter()

            cer, wer = score(reference, result.text, config.eval.normalisation)
            found, total = field_accuracy(fields, result.text, config.eval.normalisation)
            rows.append(
                {
                    "doc_id": str(row.doc_id),
                    "doc_type": str(row.doc_type),
                    "split": str(row.split),
                    "degradation": str(row.degradation),
                    "level": int(row.level),
                    "method": method.name,
                    "engine": method.engine.name,
                    "engine_version": versions[method.name],
                    "preprocessing": method.pipeline_name,
                    "cer": cer,
                    "wer": wer,
                    "field_accuracy": (found / total) if total else float("nan"),
                    "n_fields": total,
                    "n_fields_found": found,
                    "mean_confidence": result.mean_confidence,
                    "runtime_ms": (after_ocr - started) * 1000.0,
                    "preprocess_ms": (after_preprocess - started) * 1000.0,
                    "ocr_ms": (after_ocr - after_preprocess) * 1000.0,
                }
            )

    frame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    return frame.sort_values(["doc_id", "degradation", "level", "method"], ignore_index=True)


def _load_fields(path: Path) -> dict[str, str]:
    """Load a document's ground-truth field map.

    Args:
        path: The ``<doc_id>.json`` written by the generator.

    Returns:
        The ``key -> value`` pairs, empty when the file is absent.
    """
    import json

    if not path.is_file():
        logger.warning("no ground-truth fields at %s; field accuracy will be nan", path)
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in (payload.get("fields") or {}).items()}


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per method.

    Args:
        results: The long-format comparison results.

    Returns:
        One row per method, best CER first.
    """
    return (
        results.groupby(["method", "engine", "engine_version", "preprocessing"], as_index=False)
        .agg(
            cer_mean=("cer", "mean"),
            cer_median=("cer", "median"),
            wer_mean=("wer", "mean"),
            field_accuracy_mean=("field_accuracy", "mean"),
            mean_confidence=("mean_confidence", "mean"),
            ocr_ms_mean=("ocr_ms", "mean"),
            runtime_ms_mean=("runtime_ms", "mean"),
            n=("cer", "size"),
        )
        .sort_values("cer_mean", ignore_index=True)
    )


def summarise_by_degradation(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean CER per degradation and method.

    Args:
        results: The long-format comparison results.

    Returns:
        A degradation-by-method table of mean CER.
    """
    return results.pivot_table(
        index="degradation", columns="method", values="cer", aggfunc="mean"
    ).round(4)


def build_ocr_methods(
    config: Config, pipeline_name: str, engines: Sequence[str] | None = None
) -> list[OcrMethod]:
    """Build the 2x2 of engines against raw and preprocessed input.

    Args:
        config: Validated configuration.
        pipeline_name: The DIP pipeline to compare against raw input.
        engines: Engine names, defaulting to every installed engine.

    Returns:
        One method per (engine, preprocessing) pair.

    Raises:
        ValueError: If no requested engine is installed.
    """
    from doculens.ocr.registry import build_engine, installed_engines

    # None means "whatever is installed"; an empty list means the caller asked
    # for nothing. Treating the two the same turns a mistake into a silent
    # full run.
    names = installed_engines(config) if engines is None else list(engines)
    if not names:
        raise ValueError(
            "no OCR engine selected: either none was requested, or none is installed. "
            "`pip install -e '.[ml]'` adds PaddleOCR."
        )
    methods: list[OcrMethod] = []
    for name in names:
        engine = build_engine(config, name)
        methods.append(OcrMethod(f"{name}_{RAW}", engine, RAW))
        methods.append(OcrMethod(f"{name}_{pipeline_name}", engine, pipeline_name))
    return methods

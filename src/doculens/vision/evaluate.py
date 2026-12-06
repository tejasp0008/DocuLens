"""Classifier metrics, including the marker ablation docs/DESIGN_DECISIONS.md requires.

Three things are measured, and the third is the one that matters most for how
the others should be read:

* accuracy and macro-F1 on the test split, with a confusion matrix;
* accuracy broken down by degradation and severity, so "it works" is not a
  single number hiding a collapse on one condition;
* accuracy with the SPECIMEN marker present against masked.

The marker appears on exactly the two identity layouts and on no others. A
classifier can therefore separate two of five classes from that one line
without learning anything about identity documents at all. The gap between the
two numbers is how much of the headline rests on that shortcut.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pandas as pd

from doculens.config import Config
from doculens.vision.base import DocumentClassifier, Sample
from doculens.vision.dataset import conditions, degrade, load_image, masked

logger = logging.getLogger(__name__)

RESULT_COLUMNS = (
    "doc_id",
    "true_type",
    "predicted_type",
    "correct",
    "confidence",
    "degradation",
    "level",
    "marker",
    "model",
    "model_version",
)
"""Column order of the long-format classifier results."""

MARKER_PRESENT = "present"
MARKER_MASKED = "masked"


def predict_split(
    config: Config,
    classifier: DocumentClassifier,
    test: Sequence[Sample],
    show_progress: bool = True,
) -> pd.DataFrame:
    """Classify every test page under every condition, marker present and masked.

    Args:
        config: Validated configuration.
        classifier: The trained classifier.
        test: Test-split samples.
        show_progress: Whether to display a progress bar.

    Returns:
        Long-format results, one row per (page, condition, marker state).
    """
    from tqdm import tqdm

    pairs = conditions(config)
    rows: list[dict[str, object]] = []
    iterator = tqdm(test, desc="classifying", unit="doc") if show_progress else test
    for sample in iterator:
        clean = load_image(config, sample)
        for degradation, level in pairs:
            for marker in (MARKER_PRESENT, MARKER_MASKED):
                # Mask before degrading, so the mask is applied to the page and
                # then shares the page's capture conditions, as it would if the
                # marker had never been printed.
                page = clean if marker == MARKER_PRESENT else masked(config, clean)
                page = degrade(config, page, sample.doc_id, degradation, level)
                prediction = classifier.predict(page)
                rows.append(
                    {
                        "doc_id": sample.doc_id,
                        "true_type": sample.doc_type,
                        "predicted_type": prediction.doc_type,
                        "correct": int(prediction.doc_type == sample.doc_type),
                        "confidence": prediction.confidence,
                        "degradation": degradation,
                        "level": level,
                        "marker": marker,
                        "model": prediction.model,
                        "model_version": prediction.model_version,
                    }
                )
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


def accuracy(results: pd.DataFrame) -> float:
    """Return overall accuracy.

    Args:
        results: Long-format results.

    Returns:
        The fraction correct, or ``nan`` when empty.
    """
    return float(results["correct"].mean()) if len(results) else float("nan")


def macro_f1(results: pd.DataFrame, classes: Sequence[str]) -> float:
    """Return macro-averaged F1.

    Macro rather than micro because the classes are equally important here
    and micro-F1 on a balanced set is just accuracy again.

    Args:
        results: Long-format results.
        classes: All class names, so a class never predicted still counts.

    Returns:
        The macro F1, or ``nan`` when empty.
    """
    if not len(results):
        return float("nan")
    from sklearn.metrics import f1_score

    return float(
        f1_score(
            results["true_type"],
            results["predicted_type"],
            labels=list(classes),
            average="macro",
            zero_division=0,
        )
    )


def confusion(results: pd.DataFrame, classes: Sequence[str]) -> pd.DataFrame:
    """Return the confusion matrix, true rows against predicted columns.

    Args:
        results: Long-format results.
        classes: All class names, so empty rows and columns still appear.

    Returns:
        The matrix as a DataFrame.
    """
    matrix = pd.crosstab(results["true_type"], results["predicted_type"])
    return matrix.reindex(index=list(classes), columns=list(classes), fill_value=0)


def by_condition(results: pd.DataFrame) -> pd.DataFrame:
    """Return accuracy per degradation and severity.

    Args:
        results: Long-format results.

    Returns:
        One row per (degradation, level) with accuracy and sample count.
    """
    return (
        results.groupby(["degradation", "level"], as_index=False)
        .agg(accuracy=("correct", "mean"), n=("correct", "size"))
        .sort_values(["degradation", "level"], ignore_index=True)
    )


def marker_gap(results: pd.DataFrame) -> pd.DataFrame:
    """Compare accuracy with the marker present against masked.

    Reported overall and for the two identity layouts alone, because those are
    the only classes the marker appears on: a gap diluted across five classes
    understates how much those two depend on it.

    Args:
        results: Long-format results.

    Returns:
        One row per scope with both accuracies and the gap.
    """
    identity = ("pan_card", "driving_licence")
    rows = []
    for scope, frame in (
        ("all classes", results),
        ("identity layouts only", results[results["true_type"].isin(identity)]),
        ("other layouts", results[~results["true_type"].isin(identity)]),
    ):
        present = frame[frame["marker"] == MARKER_PRESENT]
        hidden = frame[frame["marker"] == MARKER_MASKED]
        rows.append(
            {
                "scope": scope,
                "accuracy_marker_present": accuracy(present),
                "accuracy_marker_masked": accuracy(hidden),
                "gap": accuracy(present) - accuracy(hidden),
                "n_per_arm": len(present),
            }
        )
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame, classes: Sequence[str]) -> dict[str, float]:
    """Return the headline metrics, marker present only.

    The headline is the marker-present arm because that is the system as it
    would actually run; the masked arm is the control that says how much of it
    is real.

    Args:
        results: Long-format results.
        classes: All class names.

    Returns:
        Accuracy and macro-F1.
    """
    present = results[results["marker"] == MARKER_PRESENT]
    return {
        "accuracy": accuracy(present),
        "macro_f1": macro_f1(present, classes),
        "n": float(len(present)),
    }

"""Layout-statistics features plus a scikit-learn classifier.

Deliberately not a neural network and deliberately interpretable. The features
are things a person could read off a page with a ruler: how much ink there is,
where it sits, how many text lines there are, how long they are, how far the
value column is indented. If a model built on those separates five templates
almost perfectly, that is itself the finding -- it says the task is template
matching, and it sets the bar the CNN has to clear to be worth its cost.
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

from doculens.vision.base import ClassifierError, Prediction

logger = logging.getLogger(__name__)

ROW_BANDS = 16
"""Horizontal bands the page is divided into for the ink profile."""

COLUMN_BANDS = 8
"""Vertical bands, which is what distinguishes a two-column form from a card."""

_INK_THRESHOLD = 128
_FEATURE_NAMES = (
    *[f"row_ink_{i}" for i in range(ROW_BANDS)],
    *[f"col_ink_{i}" for i in range(COLUMN_BANDS)],
    "ink_fraction",
    "n_text_rows",
    "mean_run_length",
    "max_run_length",
    "first_ink_row",
    "last_ink_row",
    "left_margin",
    "right_extent",
    "row_ink_std",
)
FEATURE_COUNT = len(_FEATURE_NAMES)


def features(image: np.ndarray) -> np.ndarray:
    """Compute layout statistics for one page.

    Everything is normalised by page size, so the features do not change if the
    canvas is resized and a model trained at one resolution still means
    something at another.

    Args:
        image: Grayscale page.

    Returns:
        A 1-D float32 feature vector of length :data:`FEATURE_COUNT`.
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = image.shape
    ink = (image < _INK_THRESHOLD).astype(np.float32)

    row_profile = ink.mean(axis=1)
    column_profile = ink.mean(axis=0)
    row_bands = [float(b.mean()) for b in np.array_split(row_profile, ROW_BANDS)]
    column_bands = [float(b.mean()) for b in np.array_split(column_profile, COLUMN_BANDS)]

    text_rows = row_profile > 0.005
    n_text_rows = float(text_rows.sum()) / height
    runs = _runs(text_rows)
    mean_run = float(np.mean(runs)) / height if runs else 0.0
    max_run = float(np.max(runs)) / height if runs else 0.0

    rows_with_ink = np.flatnonzero(text_rows)
    first_row = float(rows_with_ink[0]) / height if rows_with_ink.size else 0.0
    last_row = float(rows_with_ink[-1]) / height if rows_with_ink.size else 0.0

    columns_with_ink = np.flatnonzero(column_profile > 0.002)
    left = float(columns_with_ink[0]) / width if columns_with_ink.size else 0.0
    right = float(columns_with_ink[-1]) / width if columns_with_ink.size else 0.0

    return np.asarray(
        [
            *row_bands,
            *column_bands,
            float(ink.mean()),
            n_text_rows,
            mean_run,
            max_run,
            first_row,
            last_row,
            left,
            right,
            float(row_profile.std()),
        ],
        dtype=np.float32,
    )


def _runs(mask: np.ndarray) -> list[int]:
    """Return the lengths of contiguous True runs.

    Args:
        mask: Boolean array over rows.

    Returns:
        Run lengths, empty when nothing is set.
    """
    lengths: list[int] = []
    current = 0
    for value in mask:
        if value:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


class BaselineClassifier:
    """Layout statistics into logistic regression."""

    name = "baseline_layout"

    def __init__(self, classes: Sequence[str] = (), seed: int = 42, c: float = 1.0) -> None:
        """Initialise the classifier.

        Args:
            classes: Known class names; filled from the data on `fit`.
            seed: Seed for the solver, so a run is reproducible.
            c: Inverse regularisation strength.
        """
        self.classes = tuple(classes)
        self.seed = int(seed)
        self.c = float(c)
        self._model: SkPipeline | None = None

    def version(self) -> str:
        """Return a version fingerprint for labelling results."""
        import sklearn

        return f"sklearn{sklearn.__version__}-logreg-C{self.c:g}-f{FEATURE_COUNT}"

    def fit(self, images: Sequence[np.ndarray], labels: Sequence[str]) -> None:
        """Train on labelled pages.

        Args:
            images: Training pages.
            labels: Ground-truth layout per page.

        Raises:
            ClassifierError: If fewer than two classes are present.
        """
        if len(set(labels)) < 2:
            raise ClassifierError("need at least two classes to train a classifier")
        matrix = np.stack([features(image) for image in images])
        self.classes = tuple(sorted(set(labels)))
        self._model = SkPipeline(
            [
                ("scale", StandardScaler()),
                (
                    "logreg",
                    # `multi_class` was removed in scikit-learn 1.9; multinomial
                    # is the default for more than two classes.
                    LogisticRegression(C=self.c, max_iter=2000, random_state=self.seed),
                ),
            ]
        )
        self._model.fit(matrix, list(labels))
        logger.info("baseline trained on %d pages, %d classes", len(images), len(self.classes))

    def predict(self, image: np.ndarray) -> Prediction:
        """Classify one page.

        Args:
            image: The page.

        Returns:
            The prediction.

        Raises:
            ClassifierError: If the model has not been trained or loaded.
        """
        if self._model is None:
            raise ClassifierError("baseline classifier is not trained; call fit or load first")
        probabilities = self._model.predict_proba(features(image).reshape(1, -1))[0]
        order = list(self._model.classes_)
        scores = {str(name): float(p) for name, p in zip(order, probabilities, strict=True)}
        best = max(scores, key=scores.__getitem__)
        return Prediction(
            doc_type=best,
            confidence=scores[best],
            scores=scores,
            model=self.name,
            model_version=self.version(),
        )

    def save(self, path: Path) -> None:
        """Persist the trained model.

        Args:
            path: Destination file.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump({"model": self._model, "classes": self.classes}, handle)

    def load(self, path: Path) -> None:
        """Restore a trained model.

        Args:
            path: Source file.

        Raises:
            ClassifierError: If the file is missing.
        """
        if not path.is_file():
            raise ClassifierError(f"no trained baseline at {path}; run `doculens train-classifier`")
        with path.open("rb") as handle:
            payload = pickle.load(handle)  # noqa: S301 - our own artefact
        self._model = payload["model"]
        self.classes = tuple(payload["classes"])

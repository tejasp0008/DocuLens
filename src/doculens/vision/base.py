"""Document classification: the contract and the labelled sample.

The classifier picks which of the five layouts a page is, which is what lets
the pipeline be chosen per document type rather than applied uniformly.

A warning that belongs at the top of the module, not buried in a report: these
are **synthetic, templated layouts**. Every page comes from one of five fixed
templates with the same font, the same margins and the same field order. The
task is much closer to template matching than to reading real paper, and any
accuracy from it must be reported with that qualifier attached. See
``docs/MODEL_CARD.md``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ClassifierError(RuntimeError):
    """Raised when a classifier cannot be trained, loaded or used."""


class Prediction(BaseModel):
    """One classification.

    Attributes:
        doc_type: The predicted layout.
        confidence: Probability assigned to it, on ``[0, 1]``.
        scores: Probability per class, summing to about 1.
        model: Name of the model that produced this.
        model_version: Version or configuration fingerprint of that model.
    """

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    doc_type: str
    confidence: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)
    model: str = "unknown"
    model_version: str = "unknown"


class Sample(BaseModel):
    """One labelled page.

    Attributes:
        doc_id: Identifier.
        doc_type: Ground-truth layout.
        split: ``train``, ``val`` or ``test``.
        path: Repository-relative path of the rendered page.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    doc_type: str
    split: str
    path: str


@runtime_checkable
class DocumentClassifier(Protocol):
    """Structural type of a document-layout classifier."""

    name: str
    classes: tuple[str, ...]

    def fit(self, images: Sequence[np.ndarray], labels: Sequence[str]) -> None:
        """Train on labelled pages.

        Args:
            images: Training pages.
            labels: Ground-truth layout per page.
        """
        ...

    def predict(self, image: np.ndarray) -> Prediction:
        """Classify one page.

        Args:
            image: The page. Not mutated.

        Returns:
            The prediction.
        """
        ...

    def save(self, path: Path) -> None:
        """Persist the trained model.

        Args:
            path: Destination file.
        """
        ...

    def load(self, path: Path) -> None:
        """Restore a trained model.

        Args:
            path: Source file.
        """
        ...

    def version(self) -> str:
        """Return a version string, for labelling results."""
        ...

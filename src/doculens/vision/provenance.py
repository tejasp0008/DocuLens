"""Training provenance for a classifier run: a sidecar JSON next to the weights.

A weights file with no record of how it was made cannot be compared with
another one, which is the position the CNN is in (see ``docs/MODEL_CARD.md``).
Everything a rerun would need goes in the sidecar, plus the validation numbers
the selection rule reads.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

SEED_UNRECORDED = "unrecorded"
"""Seed label for weights whose training configuration was never written down."""


def sha256_file(path: Path) -> str:
    """Hash a file's bytes.

    Args:
        path: File to hash.

    Returns:
        Hex digest, or ``"absent"`` if the file does not exist.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "absent"


def sidecar_path(weights: Path) -> Path:
    """Return the sidecar that belongs to a weights file."""
    return weights.with_suffix(".json")


def seed_of(weights: Path, default: str = SEED_UNRECORDED) -> str:
    """Read a run's seed from its sidecar.

    Args:
        weights: Weights file.
        default: Label when there is no sidecar.

    Returns:
        The seed as a string.
    """
    side = sidecar_path(weights)
    if side.is_file():
        return str(json.loads(side.read_text(encoding="utf-8")).get("seed", default))
    return default


def validation_scorer(
    classifier, images: Sequence[np.ndarray], labels: Sequence[str]
) -> Callable[[], tuple[float, float]]:
    """Build a function scoring the current model on the validation pages.

    Args:
        classifier: A classifier with ``predict``.
        images: Validation pages (clean, as the training command reports).
        labels: True layouts.

    Returns:
        A callable returning ``(accuracy, mean negative log-likelihood)``.
    """

    def score() -> tuple[float, float]:
        correct, nll = 0, 0.0
        for image, label in zip(images, labels, strict=True):
            prediction = classifier.predict(image)
            correct += prediction.doc_type == label
            nll += -float(np.log(max(prediction.scores.get(label, 0.0), 1e-12)))
        return correct / len(images), nll / len(images)

    return score


def write_sidecar(path: Path, record: dict) -> Path:
    """Write the provenance record next to the weights.

    Args:
        path: The weights file.
        record: Provenance fields; a UTC timestamp is added.

    Returns:
        The sidecar path.
    """
    out = sidecar_path(path)
    payload = {**record, "timestamp_utc": datetime.now(UTC).isoformat(timespec="seconds")}
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out

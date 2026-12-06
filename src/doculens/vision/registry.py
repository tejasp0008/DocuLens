"""Building the configured classifier, so no caller names a class."""

from __future__ import annotations

import logging

from doculens.config import Config
from doculens.vision.base import ClassifierError, DocumentClassifier

logger = logging.getLogger(__name__)

CLASSIFIERS = ("baseline", "cnn")
"""Classifier implementations selectable through ``classifier.model``."""


def build_classifier(config: Config, model: str | None = None) -> DocumentClassifier:
    """Build the configured document classifier.

    Args:
        config: Validated configuration.
        model: Override for ``classifier.model``.

    Returns:
        The classifier.

    Raises:
        ClassifierError: If the name is unknown.
    """
    name = model or config.classifier.model
    if name not in CLASSIFIERS:
        raise ClassifierError(f"unknown classifier {name!r}; available: {list(CLASSIFIERS)}")
    if name == "baseline":
        from doculens.vision.baseline import BaselineClassifier

        return BaselineClassifier(seed=config.seed, c=config.classifier.baseline.c)

    from doculens.vision.cnn import CNNClassifier

    cnn = config.classifier.cnn
    return CNNClassifier(
        arch=cnn.arch,
        image_size=cnn.image_size,
        epochs=cnn.epochs,
        batch_size=cnn.batch_size,
        lr=cnn.lr,
        device=cnn.device,
        seed=config.seed,
    )


def model_path(config: Config, model: str) -> object:
    """Return where a trained model of this kind is stored.

    Args:
        config: Validated configuration.
        model: Classifier name.

    Returns:
        The path.
    """
    suffix = "pkl" if model == "baseline" else "pt"
    return config.paths.models_dir / f"classifier_{model}.{suffix}"


def serving_path(config: Config, model: str) -> object:
    """Return the weights the agent and tools load for ``model``.

    ``classifier.cnn.weights`` names the selected seed's file; training still
    writes to :func:`model_path`, so a default run cannot overwrite it.

    Args:
        config: Validated configuration.
        model: Classifier name.

    Returns:
        The path.
    """
    if model == "cnn" and config.classifier.cnn.weights:
        return config.paths.root / config.classifier.cnn.weights
    return model_path(config, model)

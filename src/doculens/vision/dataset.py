"""A balanced, seeded corpus for the layout classifier.

Neither existing corpus can train this. ``data/manifest_clean.csv`` holds two
of the five layouts, because v1 only ever evaluated OCR on claim forms and
invoices. The bundles hold four -- 300 claim forms against 46 driving licences,
and no repair estimates at all -- because bundles are built around claim
scenarios, not around class balance. Training a five-class model on either
would measure the corpus rather than the model.

So this generates its own: equal documents per layout, a split fixed before any
training, and degradations drawn from the same registry v1 uses, applied
on the fly rather than stored. On the fly because a classifier needs *fresh*
augmentation every epoch, and because storing every layout at every condition
would be 16 files per document for data that is cheap to recreate exactly.
"""

from __future__ import annotations

import json
import logging
import random
import zlib
from collections.abc import Iterator, Sequence

import numpy as np
import pandas as pd
from PIL import Image as PILImage
from tqdm import tqdm

from doculens.config import ClassifierDataConfig, Config
from doculens.data.corpus import CLEAN_CONDITION, CLEAN_LEVEL, derive_variant_rng
from doculens.data.degradations import apply_degradation
from doculens.data.generator import available_doc_types, generate_document, mask_marker
from doculens.vision.base import Sample

logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = ("doc_id", "doc_type", "split", "png")
"""Column order of the classification manifest."""

_ID_WIDTH = 4


def derive_sample_seed(global_seed: int, doc_type: str, index: int) -> int:
    """Derive a stable per-sample seed.

    Args:
        global_seed: The configured global seed.
        doc_type: Layout name.
        index: Index within that layout.

    Returns:
        A seed that depends only on those three things, so a sample's content
        never depends on how many were generated before it.
    """
    return (int(global_seed) + int(zlib.crc32(f"{doc_type}:{index}".encode()))) % (2**31)


def assign_split(index: int, total: int, data: ClassifierDataConfig) -> str:
    """Assign one sample to a split by position.

    Allocated by midpoint position rather than by rounding counts, for the same
    reason the bundle splits are: rounding collapses for small per-class groups
    and silently empties the validation split.

    Args:
        index: Position within the class.
        total: Documents in that class.
        data: Classifier data configuration holding the fractions.

    Returns:
        ``train``, ``val`` or ``test``.
    """
    fraction = (index + 0.5) / max(1, total)
    if fraction < data.split.train:
        return "train"
    if fraction < data.split.train + data.split.val:
        return "val"
    return "test"


def build_corpus(config: Config, show_progress: bool = True) -> pd.DataFrame:
    """Generate the classification corpus and write its manifest.

    Args:
        config: Validated configuration.
        show_progress: Whether to display a progress bar.

    Returns:
        The manifest, one row per document.
    """
    data = config.classifier.data
    directory = config.paths.root / data.dir
    directory.mkdir(parents=True, exist_ok=True)
    doc_types = list(available_doc_types())

    rows: list[dict[str, object]] = []
    work = [(t, i) for t in doc_types for i in range(data.per_class)]
    iterator = tqdm(work, desc="classification corpus", unit="doc") if show_progress else work
    for doc_type, index in iterator:
        doc_id = f"{doc_type}_{index:0{_ID_WIDTH}d}"
        document = generate_document(
            doc_id=doc_id,
            doc_type=doc_type,
            seed=derive_sample_seed(config.seed, doc_type, index),
            data=config.data,
        )
        png = directory / f"{doc_id}.png"
        PILImage.fromarray(document.image).save(png)
        rows.append(
            {
                "doc_id": doc_id,
                "doc_type": doc_type,
                "split": assign_split(index, data.per_class, data),
                "png": str(png.relative_to(config.paths.root)),
            }
        )

    manifest = pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))
    manifest.to_csv(config.paths.classifier_manifest, index=False)
    (directory / "classes.json").write_text(
        json.dumps({"classes": doc_types}, indent=2), encoding="utf-8"
    )
    counts = manifest.groupby(["split", "doc_type"]).size().unstack(fill_value=0)
    logger.info("generated %d classification pages\n%s", len(manifest), counts.to_string())
    return manifest


def load_manifest(config: Config) -> pd.DataFrame:
    """Load the classification manifest.

    Args:
        config: Validated configuration.

    Returns:
        The manifest.

    Raises:
        FileNotFoundError: If the corpus has not been generated.
    """
    path = config.paths.classifier_manifest
    if not path.is_file():
        raise FileNotFoundError(
            f"no classification corpus at {path}; run `doculens train-classifier` "
            "(it builds the corpus first) or `make classifier`"
        )
    return pd.read_csv(path)


def samples(manifest: pd.DataFrame, split: str | None = None) -> list[Sample]:
    """Return the manifest as validated sample records.

    Args:
        manifest: The classification manifest.
        split: Optional split filter.

    Returns:
        The samples.
    """
    frame = manifest if split is None else manifest[manifest["split"] == split]
    return [
        Sample(doc_id=str(r.doc_id), doc_type=str(r.doc_type), split=str(r.split), path=str(r.png))
        for r in frame.itertuples(index=False)
    ]


def load_image(config: Config, sample: Sample) -> np.ndarray:
    """Read one sample's page.

    Args:
        config: Validated configuration.
        sample: The sample.

    Returns:
        The page as a 2-D ``uint8`` array.

    Raises:
        FileNotFoundError: If the file is missing.
    """
    import cv2

    path = config.paths.root / sample.path
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"could not read {path}")
    return image


def conditions(config: Config) -> list[tuple[str, int]]:
    """Return every capture condition, clean first.

    Args:
        config: Validated configuration.

    Returns:
        ``(degradation, level)`` pairs.
    """
    pairs: list[tuple[str, int]] = [(CLEAN_CONDITION, CLEAN_LEVEL)]
    for name in sorted(config.degradations):
        pairs.extend((name, level) for level in sorted(config.degradations[name].levels))
    return pairs


def degrade(
    config: Config, image: np.ndarray, doc_id: str, degradation: str, level: int
) -> np.ndarray:
    """Apply one capture condition, reproducibly.

    Args:
        config: Validated configuration.
        image: The clean page.
        doc_id: Document identifier, so the noise is stable per document.
        degradation: Degradation name, or ``none``.
        level: Severity level.

    Returns:
        The degraded page, or the input when the condition is clean.
    """
    if degradation == CLEAN_CONDITION:
        return image
    params = config.degradations[degradation].params_for(level)
    rng = derive_variant_rng(config.seed, doc_id, degradation, level)
    return apply_degradation(degradation, image, rng, params)


def augmented_training_images(
    config: Config, training: Sequence[Sample], epoch: int
) -> Iterator[tuple[np.ndarray, str]]:
    """Yield training pages with a fresh degradation drawn per epoch.

    The augmentation is the project's own degradation registry rather than
    generic image transforms, because the distortions the classifier will meet
    in evaluation are exactly those. Drawing a different condition each epoch,
    seeded on ``(epoch, doc_id)``, keeps the run reproducible while still
    showing the model more than one view of each page.

    Args:
        config: Validated configuration.
        training: The training samples.
        epoch: Epoch number, mixed into the draw.

    Yields:
        ``(image, label)`` pairs.
    """
    share = config.classifier.cnn.augment_share
    choices = conditions(config)
    for sample in training:
        image = load_image(config, sample)
        rng = random.Random(derive_sample_seed(config.seed + epoch, sample.doc_id, epoch))
        if rng.random() < share:
            degradation, level = rng.choice(choices[1:])
            image = degrade(config, image, sample.doc_id, degradation, level)
        yield image, sample.doc_type


def masked(config: Config, image: np.ndarray) -> np.ndarray:
    """Return the page with the SPECIMEN marker painted out.

    Args:
        config: Validated configuration.
        image: The page. Not mutated.

    Returns:
        The masked page.
    """
    return mask_marker(image, config.data)

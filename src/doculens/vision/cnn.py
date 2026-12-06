"""A small fine-tuned CNN, as the improved classifier.

A timm ResNet-18 with ImageNet weights, fine-tuned for a handful of epochs on
CPU or Apple MPS. Chosen for being the smallest thing that is honestly a
"pretrained CNN": at 224x224 and a few dozen training pages it trains in
around a minute, which keeps the whole session reproducible on a laptop.

Reproducibility is taken seriously here because a seeded claim is easy to make
and easy to get wrong. Every source of randomness that affects the result --
torch, numpy, Python's RNG, the augmentation draw and the batch order -- is
seeded from the project seed, and the test suite asserts that two runs agree
rather than trusting that they do.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from doculens.vision.base import ClassifierError, Prediction

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

INSTALL_HINT = """
The CNN classifier needs torch and timm, which are optional.

  pip install -e '.[ml]'
""".strip()


def _torch():
    """Import torch, translating a missing install into a clear error.

    Returns:
        The ``torch`` module.

    Raises:
        ClassifierError: If torch is not installed.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised by the extra
        raise ClassifierError(f"{INSTALL_HINT}\n\nUnderlying error: {exc}") from exc
    return torch


def resolve_device(requested: str) -> str:
    """Pick the device to train and infer on.

    Args:
        requested: ``auto``, ``cpu``, ``mps`` or ``cuda``.

    Returns:
        The device string actually used. ``auto`` prefers MPS on Apple silicon
        and falls back to CPU; it never silently picks a device the machine
        does not have.
    """
    torch = _torch()
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def preprocess(image: np.ndarray, size: int) -> np.ndarray:
    """Turn a page into a normalised 3-channel tensor array.

    Args:
        image: Grayscale or BGR page.
        size: Target square side.

    Returns:
        A ``(3, size, size)`` float32 array, ImageNet-normalised.
    """
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    resized /= 255.0
    resized = (resized - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(
        IMAGENET_STD, dtype=np.float32
    )
    return np.transpose(resized, (2, 0, 1))


class CNNClassifier:
    """A fine-tuned timm backbone."""

    name = "cnn_resnet18"

    def __init__(
        self,
        classes: Sequence[str] = (),
        arch: str = "resnet18",
        image_size: int = 224,
        epochs: int = 6,
        batch_size: int = 16,
        lr: float = 3e-4,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        """Initialise the classifier.

        Args:
            classes: Known class names; filled from the data on `fit`.
            arch: timm architecture name.
            image_size: Square input side.
            epochs: Fine-tuning epochs.
            batch_size: Mini-batch size.
            lr: Learning rate for AdamW.
            device: ``auto``, ``cpu``, ``mps`` or ``cuda``.
            seed: Seed for every source of randomness in training.
        """
        self.classes = tuple(classes)
        self.arch = arch
        self.image_size = int(image_size)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.device = device
        self.seed = int(seed)
        self._model = None
        self._resolved_device: str | None = None

    def version(self) -> str:
        """Return a version fingerprint for labelling results."""
        try:
            import timm

            timm_version = timm.__version__
        except ImportError:  # pragma: no cover
            timm_version = "unknown"
        return f"timm{timm_version}-{self.arch}-e{self.epochs}-s{self.image_size}"

    def _seed_everything(self) -> None:
        """Seed every RNG that can change the trained weights."""
        torch = _torch()
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(self.seed)

    def _build(self, n_classes: int):
        """Construct the backbone with a fresh head.

        Args:
            n_classes: Number of output classes.

        Returns:
            The model, on the resolved device.

        Raises:
            ClassifierError: If timm is not installed.
        """
        torch = _torch()
        try:
            import timm
        except ImportError as exc:  # pragma: no cover
            raise ClassifierError(f"{INSTALL_HINT}\n\nUnderlying error: {exc}") from exc
        model = timm.create_model(self.arch, pretrained=True, num_classes=n_classes, in_chans=3)
        self._resolved_device = resolve_device(self.device)
        return model.to(torch.device(self._resolved_device))

    def fit(self, images: Sequence[np.ndarray], labels: Sequence[str]) -> None:
        """Fine-tune on labelled pages.

        Args:
            images: Training pages.
            labels: Ground-truth layout per page.

        Raises:
            ClassifierError: If fewer than two classes are present.
        """
        torch = _torch()
        if len(set(labels)) < 2:
            raise ClassifierError("need at least two classes to train a classifier")
        self._seed_everything()
        self.classes = tuple(sorted(set(labels)))
        index = {name: i for i, name in enumerate(self.classes)}

        model = self._build(len(self.classes))
        device = torch.device(self._resolved_device or "cpu")
        x = torch.from_numpy(np.stack([preprocess(image, self.image_size) for image in images])).to(
            device
        )
        y = torch.tensor([index[label] for label in labels], dtype=torch.long, device=device)

        optimiser = torch.optim.AdamW(model.parameters(), lr=self.lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        generator = torch.Generator().manual_seed(self.seed)
        model.train()
        for epoch in range(self.epochs):
            order = torch.randperm(len(x), generator=generator)
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(model(x[batch]), y[batch])
                loss.backward()
                optimiser.step()
                total += float(loss.item()) * len(batch)
            logger.info("epoch %d/%d loss %.4f", epoch + 1, self.epochs, total / len(x))
        model.eval()
        self._model = model

    def fit_batches(self, batches, n_classes_hint: Sequence[str], on_epoch=None) -> None:
        """Fine-tune from a per-epoch generator, so augmentation can vary.

        Args:
            batches: Callable taking an epoch number and returning an iterable
                of ``(image, label)`` pairs.
            n_classes_hint: The full class list, so the head is sized even if
                an epoch happens not to contain every class.
            on_epoch: Optional callback ``(epoch_number, mean_train_loss)``,
                called with the model in eval mode and usable for ``predict``.
        """
        torch = _torch()
        self._seed_everything()
        self.classes = tuple(sorted(set(n_classes_hint)))
        index = {name: i for i, name in enumerate(self.classes)}
        model = self._build(len(self.classes))
        device = torch.device(self._resolved_device or "cpu")
        optimiser = torch.optim.AdamW(model.parameters(), lr=self.lr)
        loss_fn = torch.nn.CrossEntropyLoss()
        generator = torch.Generator().manual_seed(self.seed)

        model.train()
        for epoch in range(self.epochs):
            pairs = list(batches(epoch))
            x = torch.from_numpy(
                np.stack([preprocess(image, self.image_size) for image, _ in pairs])
            ).to(device)
            y = torch.tensor([index[label] for _, label in pairs], dtype=torch.long, device=device)
            order = torch.randperm(len(x), generator=generator)
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                optimiser.zero_grad()
                loss = loss_fn(model(x[batch]), y[batch])
                loss.backward()
                optimiser.step()
                total += float(loss.item()) * len(batch)
            logger.info("epoch %d/%d loss %.4f", epoch + 1, self.epochs, total / len(x))
            if on_epoch is not None:
                model.eval()
                self._model = model
                on_epoch(epoch + 1, total / len(x))
                model.train()
        model.eval()
        self._model = model

    def predict(self, image: np.ndarray) -> Prediction:
        """Classify one page.

        Args:
            image: The page.

        Returns:
            The prediction.

        Raises:
            ClassifierError: If the model has not been trained or loaded.
        """
        torch = _torch()
        if self._model is None:
            raise ClassifierError("CNN classifier is not trained; call fit or load first")
        device = torch.device(self._resolved_device or "cpu")
        tensor = torch.from_numpy(preprocess(image, self.image_size)).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = self._model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
        scores = {name: float(p) for name, p in zip(self.classes, probabilities, strict=True)}
        best = max(scores, key=scores.__getitem__)
        return Prediction(
            doc_type=best,
            confidence=scores[best],
            scores=scores,
            model=self.name,
            model_version=self.version(),
        )

    def save(self, path: Path) -> None:
        """Persist the fine-tuned weights.

        Args:
            path: Destination file.

        Raises:
            ClassifierError: If the model has not been trained.
        """
        torch = _torch()
        if self._model is None:
            raise ClassifierError("nothing to save; the CNN is not trained")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self._model.state_dict(),
                "classes": list(self.classes),
                "arch": self.arch,
                "image_size": self.image_size,
            },
            path,
        )

    def load(self, path: Path) -> None:
        """Restore fine-tuned weights.

        Args:
            path: Source file.

        Raises:
            ClassifierError: If the file is missing.
        """
        torch = _torch()
        if not path.is_file():
            raise ClassifierError(f"no trained CNN at {path}; run `doculens train-classifier`")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.classes = tuple(payload["classes"])
        self.arch = payload.get("arch", self.arch)
        self.image_size = int(payload.get("image_size", self.image_size))
        model = self._build(len(self.classes))
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self._model = model

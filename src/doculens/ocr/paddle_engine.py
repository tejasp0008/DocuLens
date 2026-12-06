"""PaddleOCR-backed :class:`~doculens.ocr.base.OCREngine`.

A learned detector-plus-recogniser, chosen as the contrast to Tesseract because
it fails differently: Tesseract wants a clean binarised page and PaddleOCR was
trained on photographs, so the preprocessing that rescues one may well damage
the other. ``docs/EXTENDING.md`` has predicted that since v1; this engine is
what makes it measurable instead of asserted.

Two honest differences from Tesseract, both visible in the result:

* **Granularity.** PaddleOCR detects and recognises whole text *lines*. One
  entry in :attr:`OCRResult.words` is therefore a line, and
  :attr:`OCRResult.granularity` says so. Splitting a line box into per-word
  boxes would be inventing coordinates the model never produced.
* **Confidence scale.** PaddleOCR reports ``[0, 1]`` and Tesseract ``[0, 100]``.
  This engine rescales at the boundary so that a threshold configured once
  means the same thing whichever engine is selected.

The import is lazy, so the core install keeps working without the ``ml`` extra;
the failure, when it comes, names the extra to install.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from statistics import fmean
from threading import Lock
from typing import Any

import cv2
import numpy as np

from doculens.ocr.base import CONFIDENCE_MAX, Image, OCRError, OCRResult, WordBox

logger = logging.getLogger(__name__)

INSTALL_HINT = """
PaddleOCR is not installed. It is an optional dependency, kept out of the core
install so that the v1 pipeline needs nothing heavy.

Install it with the ml extra:
  pip install -e '.[ml]'

Or directly, holding the pins that v1's results depend on:
  pip install 'paddleocr>=2.7' 'paddlepaddle>=2.6' \\
      'opencv-python-headless==5.0.0.93' 'opencv-contrib-python==5.0.0.93'

The opencv pins matter: paddleocr pulls opencv variants that install over the
same `cv2` module, and a different cv2 build would change the v1 DIP results.
""".strip()

_CONFIDENCE_SCALE = 100.0
"""PaddleOCR reports [0, 1]; the project reports [0, 100]."""


class PaddleMissingError(OCRError):
    """Raised when PaddleOCR is not installed."""


@dataclass
class PaddleOCREngine:
    """Reads text with PaddleOCR.

    Attributes:
        lang: Recognition language, for example ``en``.
        use_angle_cls: Whether to run the text-direction classifier. Off by
            default: the corpus is deskewed by the pipeline or only mildly
            rotated, and the classifier costs a pass for nothing.
        name: Engine name as recorded in results.
    """

    lang: str = "en"
    use_angle_cls: bool = False
    name: str = "paddleocr"
    _engine: Any = field(default=None, repr=False, compare=False)
    _lock: Lock = field(default_factory=Lock, repr=False, compare=False)

    @classmethod
    def from_config(cls, config: Any) -> PaddleOCREngine:
        """Build an engine from the ``ocr.paddle`` config section.

        Args:
            config: The parsed PaddleOCR settings.

        Returns:
            The configured engine.
        """
        return cls(lang=config.lang, use_angle_cls=config.use_angle_cls)

    @staticmethod
    def available() -> bool:
        """Report whether PaddleOCR can be imported.

        Returns:
            True when the optional dependency is installed.
        """
        try:
            import paddleocr  # noqa: F401
        except Exception:  # noqa: BLE001 - any import failure means unavailable
            return False
        return True

    def version(self) -> str:
        """Return the PaddleOCR version, for labelling results.

        Returns:
            A version such as ``2.10.0``, or ``unknown``.

        Raises:
            PaddleMissingError: If PaddleOCR is not installed.
        """
        module = _import_paddleocr()
        return str(getattr(module, "__version__", "unknown"))

    def _ensure(self) -> Any:
        """Return the lazily constructed PaddleOCR instance.

        Model files are downloaded on first construction, which is why this is
        deferred rather than done in ``__init__``: importing the module must
        not reach the network.

        Returns:
            The live PaddleOCR object.
        """
        if self._engine is not None:
            return self._engine
        with self._lock:
            if self._engine is None:
                module = _import_paddleocr()
                # Paddle's own logging is extremely noisy at INFO.
                os.environ.setdefault("GLOG_minloglevel", "2")
                logger.info(
                    "initialising PaddleOCR (lang=%s); first run downloads models", self.lang
                )
                self._engine = module.PaddleOCR(
                    use_angle_cls=self.use_angle_cls,
                    lang=self.lang,
                    show_log=False,
                )
        return self._engine

    def read(self, image: Image) -> str:
        """Recognise text in ``image``.

        Args:
            image: Grayscale or BGR ``uint8`` image. Not mutated.

        Returns:
            The transcript, or ``""`` when nothing was detected.
        """
        return self.read_detailed(image, include_words=False).text

    def read_detailed(self, image: Image, include_words: bool = True) -> OCRResult:
        """Recognise text and report line boxes and confidences.

        Unlike Tesseract there is no cheaper text-only path: detection and
        recognition happen together, so ``include_words`` only controls whether
        the boxes are returned, not how much work is done.

        Args:
            image: Grayscale or BGR ``uint8`` image. Not mutated.
            include_words: Whether to return the per-line boxes.

        Returns:
            The result, with ``granularity='line'``.

        Raises:
            OCRError: If ``image`` is not a numpy array.
        """
        if not isinstance(image, np.ndarray):
            raise OCRError(
                f"PaddleOCREngine.read_detailed expected a numpy array, got {type(image)!r}"
            )
        prepared = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        engine = self._ensure()
        try:
            # PaddleOCR holds mutable predictor state; one call at a time.
            with self._lock:
                raw = engine.ocr(prepared, cls=self.use_angle_cls)
        except Exception as exc:  # noqa: BLE001 - never abort a whole evaluation
            logger.warning("paddleocr failed on an image: %s", exc)
            return OCRResult(
                text="", engine=self.name, engine_version=self.version(), granularity="line"
            )

        lines = _flatten(raw)
        lines.sort(key=lambda item: (item[1][1], item[1][0]))  # top, then left
        text = "\n".join(item[0] for item in lines)
        boxes = tuple(
            WordBox(
                text=content,
                confidence=min(confidence * _CONFIDENCE_SCALE, CONFIDENCE_MAX),
                left=left,
                top=top,
                width=width,
                height=height,
            )
            for content, (left, top, width, height), confidence in lines
        )
        mean = fmean(box.confidence for box in boxes) if boxes else None
        return OCRResult(
            text=text,
            mean_confidence=mean,
            words=boxes if include_words else (),
            engine=self.name,
            engine_version=self.version(),
            granularity="line",
        )


def _import_paddleocr() -> Any:
    """Import PaddleOCR, translating a missing install into a clear error.

    Returns:
        The ``paddleocr`` module.

    Raises:
        PaddleMissingError: If the import fails for any reason.
    """
    try:
        import paddleocr
    except Exception as exc:  # noqa: BLE001 - a broken install is still missing
        raise PaddleMissingError(f"{INSTALL_HINT}\n\nUnderlying error: {exc}") from exc
    return paddleocr


def _flatten(raw: Any) -> list[tuple[str, tuple[int, int, int, int], float]]:
    """Normalise PaddleOCR's nested output into flat line records.

    The shape differs between versions -- 2.x returns a list per image, and an
    empty page can come back as ``[None]`` -- so this is defensive on purpose.

    Args:
        raw: Whatever ``PaddleOCR.ocr`` returned.

    Returns:
        ``(text, (left, top, width, height), confidence)`` per detected line.
    """
    if not raw:
        return []
    pages = raw if isinstance(raw[0], list) or raw[0] is None else [raw]
    records: list[tuple[str, tuple[int, int, int, int], float]] = []
    for page in pages:
        for entry in page or ():
            try:
                polygon, (content, confidence) = entry
                xs = [float(point[0]) for point in polygon]
                ys = [float(point[1]) for point in polygon]
            except (TypeError, ValueError, IndexError):
                logger.debug("skipping unrecognised paddleocr entry: %r", entry)
                continue
            text = str(content).strip()
            if not text:
                continue
            left, top = int(min(xs)), int(min(ys))
            records.append(
                (
                    text,
                    (max(0, left), max(0, top), int(max(xs) - left), int(max(ys) - top)),
                    float(confidence),
                )
            )
    return records

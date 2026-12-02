"""OCR engine abstraction.

Evaluation never imports a concrete engine: it is handed an :class:`OCREngine`.
Adding PaddleOCR or TrOCR therefore means writing one class in this package and
selecting it in the config -- the runner, the metrics and the report are
untouched. See ``docs/EXTENDING.md``.

The interface carries two methods. :meth:`OCREngine.read_detailed` is the real
one: it returns the transcript together with per-word boxes and confidences,
which field extraction needs to crop a value region and which the agent's
"unreadable document" rule needs to decide whether a page can be relied on.
:meth:`OCREngine.read` is a thin wrapper that returns only the text, so every
caller written against the v1 interface keeps working unchanged.

The wrapper takes ``include_words=False``, and that is not a detail. For
Tesseract the transcript comes from ``image_to_string`` and the word geometry
from a second ``image_to_data`` pass; making ``read`` always collect words
would double the cost of every call in the v1 evaluation for data it then
discards. The flag keeps ``read`` exactly as expensive as it was.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Image = np.ndarray

CONFIDENCE_MIN = 0.0
CONFIDENCE_MAX = 100.0
"""Confidence is reported on 0-100, the scale Tesseract uses.

PaddleOCR reports 0-1 and is rescaled at the boundary, so that a threshold in
the config means the same thing whichever engine is selected.
"""


class WordBox(BaseModel):
    """One recognised word and where it was found.

    Attributes:
        text: The word.
        confidence: Recogniser confidence on ``[0, 100]``.
        left: Left edge in page pixels.
        top: Top edge in page pixels.
        width: Width in pixels.
        height: Height in pixels.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    confidence: float = Field(ge=CONFIDENCE_MIN, le=CONFIDENCE_MAX)
    left: int = Field(ge=0)
    top: int = Field(ge=0)
    width: int = Field(ge=0)
    height: int = Field(ge=0)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """Return ``(left, top, width, height)``."""
        return self.left, self.top, self.width, self.height


class OCRResult(BaseModel):
    """A transcript with the evidence behind it.

    Attributes:
        text: The transcript, exactly as the engine produced it. For Tesseract
            this is ``image_to_string`` output, unchanged from v1, so CER
            computed from it is comparable with every earlier result.
        mean_confidence: Mean per-word confidence on ``[0, 100]``, or ``None``
            when no word was recognised or words were not requested. ``None``
            and ``0.0`` mean different things and are not interchangeable: the
            first is "not measured", the second is "measured, and terrible".
        words: Per-word boxes and confidences, empty when not requested.
        engine: Engine name, for example ``tesseract``.
        engine_version: Engine version, recorded so a result can be attributed
            to the thing that produced it.
        granularity: What one entry in ``words`` actually is. Tesseract reports
            per word; PaddleOCR detects and recognises whole text *lines* and
            reports a box per line. Splitting a line box into per-word boxes
            would be inventing geometry the engine never produced, so the
            boxes are reported at the granularity the engine works at and this
            field says which it is. A caller that needs word-level crops must
            check it rather than assume.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    mean_confidence: float | None = Field(default=None, ge=CONFIDENCE_MIN, le=CONFIDENCE_MAX)
    words: tuple[WordBox, ...] = ()
    engine: str = "unknown"
    engine_version: str = "unknown"
    granularity: Literal["word", "line"] = "word"

    @property
    def label(self) -> str:
        """Return ``engine@version``, for labelling a results row."""
        return f"{self.engine}@{self.engine_version}"

    def low_confidence_words(self, threshold: float) -> tuple[WordBox, ...]:
        """Return the words recognised below a confidence threshold.

        Args:
            threshold: Confidence below which a word is doubtful.

        Returns:
            The doubtful words, in reading order.
        """
        return tuple(word for word in self.words if word.confidence < threshold)


class OCRError(RuntimeError):
    """Raised when an OCR engine is unavailable or fails irrecoverably."""


@runtime_checkable
class OCREngine(Protocol):
    """Structural type of a text-recognition engine."""

    name: str

    def read(self, image: Image) -> str:
        """Recognise and return all text in ``image`` as a single string.

        Implementations must not mutate ``image`` and must return ``""``
        rather than raising when an image contains no legible text.

        Args:
            image: Grayscale or BGR ``uint8`` image.

        Returns:
            The transcript.
        """
        ...

    def read_detailed(self, image: Image, include_words: bool = True) -> OCRResult:
        """Recognise text and report the evidence behind it.

        Args:
            image: Grayscale or BGR ``uint8`` image. Not mutated.
            include_words: Whether to collect per-word boxes and confidences.
                False lets an engine skip work a text-only caller would throw
                away.

        Returns:
            The transcript, with word geometry and confidence when requested.
        """
        ...

    def version(self) -> str:
        """Return the engine version, for labelling results."""
        ...

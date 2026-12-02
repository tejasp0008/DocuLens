"""Building OCR engines from config, so no caller names a class.

The same rule as every other interchangeable component in this project: the
config says which engine, this module maps that onto an implementation, and the
runner is handed an :class:`~doculens.ocr.base.OCREngine`.

PaddleOCR is imported only when asked for. That keeps the core install free of
the ``ml`` extra, and means a config naming an uninstalled engine fails here,
with an install hint, rather than at import time for everybody.
"""

from __future__ import annotations

import logging

from doculens.config import OCR_ENGINES, Config
from doculens.ocr.base import OCREngine, OCRError
from doculens.ocr.tesseract_engine import TesseractEngine

logger = logging.getLogger(__name__)


def build_engine(config: Config, engine: str | None = None) -> OCREngine:
    """Build the configured OCR engine.

    Args:
        config: Validated configuration.
        engine: Override for ``ocr.engine``.

    Returns:
        The engine.

    Raises:
        OCRError: If the engine name is unknown, or its optional dependency is
            not installed.
    """
    name = engine or config.ocr.engine
    if name not in OCR_ENGINES:
        raise OCRError(f"unknown ocr.engine {name!r}; available: {list(OCR_ENGINES)}")
    if name == "tesseract":
        return TesseractEngine.from_config(config.ocr.tesseract)

    from doculens.ocr.paddle_engine import PaddleOCREngine

    paddle = config.ocr.paddle
    return PaddleOCREngine(
        lang=paddle.lang if paddle else "en",
        use_angle_cls=paddle.use_angle_cls if paddle else False,
    )


def installed_engines(config: Config) -> list[str]:
    """Return the engines that can actually be constructed right now.

    Args:
        config: Validated configuration.

    Returns:
        Engine names in declaration order, skipping any whose optional
        dependency is missing.
    """
    available: list[str] = []
    for name in OCR_ENGINES:
        try:
            build_engine(config, name)
        except OCRError as exc:
            logger.info("ocr engine %r unavailable: %s", name, str(exc).splitlines()[0])
            continue
        available.append(name)
    return available

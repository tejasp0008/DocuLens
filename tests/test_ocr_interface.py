"""The widened OCR interface, and the guarantees v1 depends on.

The central one: `read` must keep returning exactly what it returned in v1.
Every CER number in `results/` was computed from `image_to_string` output, so
if `read` started deriving its text from the word table instead -- which would
be the tidy-looking way to make it "a thin wrapper" -- every historical result
would silently stop being comparable.
"""

from __future__ import annotations

import numpy as np
import pytest

from doculens.config import OCR_ENGINES
from doculens.ocr.base import (
    CONFIDENCE_MAX,
    CONFIDENCE_MIN,
    OCREngine,
    OCRError,
    OCRResult,
    WordBox,
)
from doculens.ocr.registry import build_engine, installed_engines
from doculens.ocr.tesseract_engine import TesseractEngine

pytestmark = pytest.mark.filterwarnings("ignore")


@pytest.fixture(scope="module")
def tesseract(config):
    return TesseractEngine.from_config(config.ocr.tesseract)


@pytest.fixture(scope="module")
def text_page(config):
    """A real rendered document, not the bar pattern `text_page` draws.

    These tests are about word boxes and confidences, which only exist if
    there are words to find; `text_page` is filled rectangles and Tesseract
    correctly reports nothing on it. Rendering through the project's own
    generator keeps the test deterministic and independent of whether the
    corpus has been generated on disk.
    """
    from doculens.data.generator import generate_document

    return generate_document("doc_001", "claim_form", seed=1, data=config.data).image


# ------------------------------------------------------------- the contract


def test_tesseract_satisfies_the_widened_protocol(tesseract):
    assert isinstance(tesseract, OCREngine)


def test_read_returns_exactly_the_detailed_text(tesseract, text_page):
    """`read` is a wrapper, not a reimplementation."""
    assert tesseract.read(text_page) == tesseract.read_detailed(text_page).text


def test_read_is_unaffected_by_whether_words_were_collected(tesseract, text_page):
    with_words = tesseract.read_detailed(text_page, include_words=True)
    without = tesseract.read_detailed(text_page, include_words=False)
    assert with_words.text == without.text
    assert with_words.words and not without.words


def test_skipping_words_skips_the_second_pass(tesseract, text_page):
    """The flag exists to keep v1 calls as cheap as they were.

    Confidence comes from the word pass, so its absence is the observable
    proof that the pass did not run.
    """
    assert tesseract.read_detailed(text_page, include_words=False).mean_confidence is None


def test_confidence_is_present_and_in_range(tesseract, text_page):
    result = tesseract.read_detailed(text_page)
    assert result.mean_confidence is not None
    assert CONFIDENCE_MIN <= result.mean_confidence <= CONFIDENCE_MAX
    assert all(CONFIDENCE_MIN <= w.confidence <= CONFIDENCE_MAX for w in result.words)


def test_words_carry_usable_geometry(tesseract, text_page):
    result = tesseract.read_detailed(text_page)
    assert result.words
    for word in result.words:
        left, top, width, height = word.bbox
        assert width > 0 and height > 0
        assert 0 <= left < text_page.shape[1]
        assert 0 <= top < text_page.shape[0]
        assert word.text.strip() == word.text


def test_every_word_appears_in_the_transcript(tesseract, text_page):
    result = tesseract.read_detailed(text_page)
    transcript = result.text
    for word in result.words:
        assert word.text in transcript


def test_results_are_labelled_with_engine_and_version(tesseract, text_page):
    result = tesseract.read_detailed(text_page)
    assert result.engine == "tesseract"
    assert result.engine_version != "unknown"
    assert result.label == f"tesseract@{result.engine_version}"


def test_tesseract_reports_word_granularity(tesseract, text_page):
    assert tesseract.read_detailed(text_page).granularity == "word"


def test_a_non_array_is_refused(tesseract):
    with pytest.raises(OCRError, match="numpy array"):
        tesseract.read_detailed("not an image")  # type: ignore[arg-type]


def test_a_blank_page_yields_no_words_and_no_confidence(tesseract):
    blank = np.full((80, 200), 255, dtype=np.uint8)
    result = tesseract.read_detailed(blank)
    assert result.words == ()
    assert result.mean_confidence is None, "None means not measured, not zero confidence"


# --------------------------------------------------------------- the models


def test_confidence_outside_the_scale_is_rejected():
    with pytest.raises(ValueError):
        WordBox(text="x", confidence=101.0, left=0, top=0, width=1, height=1)


def test_low_confidence_words_can_be_selected():
    result = OCRResult(
        text="a b",
        words=(
            WordBox(text="a", confidence=95.0, left=0, top=0, width=1, height=1),
            WordBox(text="b", confidence=12.0, left=2, top=0, width=1, height=1),
        ),
    )
    doubtful = result.low_confidence_words(50.0)
    assert [w.text for w in doubtful] == ["b"]


def test_granularity_is_restricted_to_known_values():
    with pytest.raises(ValueError):
        OCRResult(text="x", granularity="paragraph")  # type: ignore[arg-type]


# -------------------------------------------------------------- the registry


def test_the_registry_builds_the_configured_engine(config):
    assert build_engine(config).name == "tesseract"


def test_an_unknown_engine_is_refused(config):
    with pytest.raises(OCRError, match="unknown ocr.engine"):
        build_engine(config, "telepathy")


def test_installed_engines_is_a_subset_of_the_implemented_ones(config):
    installed = installed_engines(config)
    assert "tesseract" in installed
    assert set(installed) <= set(OCR_ENGINES)


# ---------------------------------------------------------------- paddleocr

paddle = pytest.importorskip("paddleocr", reason="PaddleOCR is an optional ml extra")


@pytest.fixture(scope="module")
def paddle_engine(config):
    from doculens.ocr.paddle_engine import PaddleOCREngine

    return PaddleOCREngine.from_config(config.ocr.paddle)


def test_paddle_satisfies_the_protocol(paddle_engine):
    assert isinstance(paddle_engine, OCREngine)


def test_paddle_read_matches_detailed_text(paddle_engine, text_page):
    assert paddle_engine.read(text_page) == paddle_engine.read_detailed(text_page).text


def test_paddle_reports_line_granularity(paddle_engine, text_page):
    """Paddle detects lines, and says so rather than pretending otherwise."""
    result = paddle_engine.read_detailed(text_page)
    assert result.granularity == "line"
    assert result.engine == "paddleocr"
    assert result.engine_version != "unknown"


def test_paddle_confidence_is_rescaled_to_the_project_scale(paddle_engine, text_page):
    """Paddle reports [0, 1]; a threshold in config must mean one thing."""
    result = paddle_engine.read_detailed(text_page)
    if result.mean_confidence is None:
        pytest.skip("nothing detected on the synthetic page")
    assert CONFIDENCE_MIN <= result.mean_confidence <= CONFIDENCE_MAX
    assert result.mean_confidence > 1.0, "a [0, 1] value leaked through unscaled"


def test_paddle_refuses_a_non_array(paddle_engine):
    with pytest.raises(OCRError, match="numpy array"):
        paddle_engine.read_detailed(42)  # type: ignore[arg-type]

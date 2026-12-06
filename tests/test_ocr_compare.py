"""The OCR comparison harness: field accuracy, selection, schema, v1 safety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from doculens.eval.ocr_compare import (
    RAW,
    RESULT_COLUMNS,
    OcrMethod,
    build_ocr_methods,
    evaluate_methods,
    field_accuracy,
    select_documents,
    summarise,
)
from doculens.ocr.base import OCRResult, WordBox

FIELDS = {
    "policy_number": "POL-MH-2025-000001",
    "claim_number": "CLM/2025/0001234",
    "total_amount": "INR 1,15,299.55",
    "insured_name": "Diya Saraf",
}


class FixedEngine:
    """Returns a transcript chosen by the caller, ignoring the image."""

    def __init__(self, text: str, name: str = "fixed") -> None:
        self.text = text
        self.name = name

    def read(self, image):
        return self.read_detailed(image, include_words=False).text

    def read_detailed(self, image, include_words: bool = True):
        assert isinstance(image, np.ndarray)
        words = (
            tuple(
                WordBox(text=w, confidence=80.0, left=0, top=0, width=5, height=5)
                for w in self.text.split()
            )
            if include_words
            else ()
        )
        return OCRResult(
            text=self.text,
            mean_confidence=80.0 if words else None,
            words=words,
            engine=self.name,
            engine_version="0.0-test",
        )

    def version(self) -> str:
        return "0.0-test"


# ------------------------------------------------------------ field accuracy


def test_every_field_present_scores_one(config):
    transcript = " ".join(FIELDS.values())
    assert field_accuracy(FIELDS, transcript, config.eval.normalisation) == (4, 4)


def test_no_field_present_scores_zero(config):
    assert field_accuracy(FIELDS, "nothing useful here", config.eval.normalisation) == (0, 4)


def test_partial_recovery_is_counted(config):
    transcript = f"{FIELDS['policy_number']} and {FIELDS['total_amount']}"
    assert field_accuracy(FIELDS, transcript, config.eval.normalisation) == (2, 4)


def test_matching_uses_the_metric_normalisation(config):
    """Case and whitespace differences must not count as a miss.

    The metric lower-cases and collapses whitespace, so field matching has to
    as well, or engines would be penalised for layout rather than for reading.
    """
    transcript = "policy   number:   pol-mh-2025-000001"
    found, _ = field_accuracy(
        {"policy_number": "POL-MH-2025-000001"}, transcript, config.eval.normalisation
    )
    assert found == 1


def test_a_mangled_identifier_is_a_miss(config):
    """One wrong character in a policy number makes it unusable downstream."""
    found, _ = field_accuracy(
        {"policy_number": "POL-MH-2025-000001"},
        "policy number: POL-MH-2025-00000I",
        config.eval.normalisation,
    )
    assert found == 0


def test_empty_values_are_not_counted(config):
    found, total = field_accuracy({"a": "x", "b": "  "}, "x", config.eval.normalisation)
    assert (found, total) == (1, 1)


def test_a_document_with_no_fields_reports_zero_total(config):
    assert field_accuracy({}, "anything", config.eval.normalisation) == (0, 0)


# --------------------------------------------------------------- selection


def test_document_selection_is_deterministic_and_test_split_only():
    manifest = pd.DataFrame(
        {
            "doc_id": ["doc_003", "doc_001", "doc_002", "doc_009"],
            "split": ["test", "train", "test", "test"],
        }
    )
    assert select_documents(manifest, "test", None) == ["doc_002", "doc_003", "doc_009"]
    assert select_documents(manifest, "test", 2) == ["doc_002", "doc_003"]
    # Same answer every time: a sample that moved between runs could not be
    # compared with an earlier one.
    assert select_documents(manifest, "test", 2) == select_documents(manifest, "test", 2)


def test_a_limit_always_yields_at_least_one_document():
    manifest = pd.DataFrame({"doc_id": ["doc_001"], "split": ["test"]})
    assert select_documents(manifest, "test", 0) == ["doc_001"]


# ------------------------------------------------------------- the harness


@pytest.fixture
def tiny_manifest(tmp_path, config, tiny_page):
    """Write a two-condition manifest with real files on disk."""
    import json

    import cv2

    (tmp_path / "clean").mkdir()
    cv2.imwrite(str(tmp_path / "clean" / "doc_001.png"), tiny_page)
    (tmp_path / "clean" / "doc_001.txt").write_text(" ".join(FIELDS.values()), encoding="utf-8")
    (tmp_path / "clean" / "doc_001.json").write_text(
        json.dumps({"doc_id": "doc_001", "fields": FIELDS}), encoding="utf-8"
    )
    manifest = pd.DataFrame(
        {
            "doc_id": ["doc_001"],
            "doc_type": ["invoice"],
            "split": ["test"],
            "degradation": ["none"],
            "level": [0],
            "image": ["clean/doc_001.png"],
            "txt": ["clean/doc_001.txt"],
        }
    )
    import dataclasses

    paths = dataclasses.replace(config.paths, root=tmp_path, clean_dir=tmp_path / "clean")
    return dataclasses.replace(config, paths=paths), manifest


def test_results_have_the_declared_schema(tiny_manifest):
    local, manifest = tiny_manifest
    perfect = FixedEngine(" ".join(FIELDS.values()))
    results = evaluate_methods(
        local, manifest, [OcrMethod("fixed_raw", perfect, RAW)], ["doc_001"], show_progress=False
    )
    assert tuple(results.columns) == RESULT_COLUMNS
    assert len(results) == 1


def test_every_row_is_labelled_with_engine_and_version(tiny_manifest):
    local, manifest = tiny_manifest
    results = evaluate_methods(
        local,
        manifest,
        [OcrMethod("fixed_raw", FixedEngine("x"), RAW)],
        ["doc_001"],
        show_progress=False,
    )
    assert results["engine"].tolist() == ["fixed"]
    assert results["engine_version"].tolist() == ["0.0-test"]
    assert results["preprocessing"].tolist() == [RAW]


def test_a_perfect_read_scores_zero_cer_and_full_field_accuracy(tiny_manifest):
    local, manifest = tiny_manifest
    perfect = FixedEngine(" ".join(FIELDS.values()))
    results = evaluate_methods(
        local, manifest, [OcrMethod("fixed_raw", perfect, RAW)], ["doc_001"], show_progress=False
    )
    row = results.iloc[0]
    assert row["cer"] == 0.0
    assert row["field_accuracy"] == 1.0
    assert row["n_fields"] == 4


def test_summaries_are_sorted_best_first(tiny_manifest):
    local, manifest = tiny_manifest
    methods = [
        OcrMethod("good_raw", FixedEngine(" ".join(FIELDS.values()), "good"), RAW),
        OcrMethod("bad_raw", FixedEngine("nonsense", "bad"), RAW),
    ]
    results = evaluate_methods(local, manifest, methods, ["doc_001"], show_progress=False)
    overall = summarise(results)
    assert overall.iloc[0]["method"] == "good_raw"
    assert overall["n"].tolist() == [1, 1]


def test_an_unknown_document_is_refused(tiny_manifest):
    local, manifest = tiny_manifest
    with pytest.raises(ValueError, match="no manifest rows"):
        evaluate_methods(
            local,
            manifest,
            [OcrMethod("fixed_raw", FixedEngine("x"), RAW)],
            ["doc_999"],
            show_progress=False,
        )


def test_methods_are_built_as_an_engine_by_preprocessing_grid(config):
    methods = build_ocr_methods(config, "pipeline_full", ["tesseract"])
    assert [m.name for m in methods] == ["tesseract_raw", "tesseract_pipeline_full"]
    assert [m.pipeline_name for m in methods] == [RAW, "pipeline_full"]


def test_requesting_no_engines_is_refused(config):
    with pytest.raises(ValueError, match="no OCR engine"):
        build_ocr_methods(config, "pipeline_full", [])


# ------------------------------------------------------------- v1 safety


def test_the_comparison_writes_to_its_own_file_not_v1s(config):
    """`results_long.csv` is a committed artefact `make all` must reproduce.

    Appending another engine's rows to it would make that claim untestable, so
    the comparison has its own file in the same long format.
    """
    from doculens.eval.runner import RESULT_COLUMNS as V1_COLUMNS

    shared = {"doc_id", "doc_type", "split", "degradation", "level", "method", "cer", "wer"}
    assert shared <= set(V1_COLUMNS)
    assert shared <= set(RESULT_COLUMNS)
    assert set(RESULT_COLUMNS) != set(V1_COLUMNS), "the comparison carries extra columns"

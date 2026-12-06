"""Stored transcripts, and recomputing metrics from them without an engine.

The reason this exists is concrete. When the generator's wall-clock defect was
fixed, 247 completed OCR calls had to be discarded: their CER had been computed
against a reference text that described a different document, and the text the
engines actually read had not been kept. v1's runner had always stored its
transcripts, which is the only reason the defect could be diagnosed at all.
These tests hold the property that made that possible.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from doculens.eval.ocr_compare import (
    RAW,
    RESULT_COLUMNS,
    STATUS_ERROR,
    STATUS_OK,
    TRANSCRIPT_FIELDS,
    TRANSCRIPT_KEY_COLUMNS,
    CheckpointStore,
    OcrMethod,
    TranscriptStore,
    checkpoint_path,
    evaluate_methods,
    rescore_from_transcripts,
    transcript_path,
)
from doculens.ocr.base import OCRError, OCRResult, WordBox

FIELDS = {"policy_number": "POL-MH-2025-000001", "total_amount": "INR 1,15,299.55"}
REFERENCE = " ".join(FIELDS.values())


class ScriptedEngine:
    """Returns a fixed transcript and counts its calls."""

    def __init__(self, text: str = REFERENCE, name: str = "scripted", version: str = "1.0") -> None:
        self.text = text
        self.name = name
        self._version = version
        self.calls = 0

    def read(self, image):
        return self.read_detailed(image, include_words=False).text

    def read_detailed(self, image, include_words: bool = True):
        assert isinstance(image, np.ndarray)
        self.calls += 1
        words = tuple(
            WordBox(text=w, confidence=77.0, left=0, top=0, width=4, height=4)
            for w in self.text.split()
        )
        return OCRResult(
            text=self.text,
            mean_confidence=77.0,
            words=words if include_words else (),
            engine=self.name,
            engine_version=self._version,
        )

    def version(self) -> str:
        return self._version


class BrokenEngine(ScriptedEngine):
    """Fails the way a missing binary would."""

    def read_detailed(self, image, include_words: bool = True):
        self.calls += 1
        raise OCRError("engine exploded")


@pytest.fixture
def corpus(tmp_path, config, tiny_page):
    """A two-condition, one-document corpus whose reference text is editable."""
    import cv2

    (tmp_path / "clean").mkdir()
    cv2.imwrite(str(tmp_path / "clean" / "doc_001.png"), tiny_page)
    (tmp_path / "clean" / "doc_001.txt").write_text(REFERENCE, encoding="utf-8")
    (tmp_path / "clean" / "doc_001.json").write_text(
        json.dumps({"doc_id": "doc_001", "fields": FIELDS}), encoding="utf-8"
    )
    manifest = pd.DataFrame(
        {
            "doc_id": ["doc_001", "doc_001"],
            "doc_type": ["invoice", "invoice"],
            "split": ["test", "test"],
            "degradation": ["none", "blur"],
            "level": [0, 1],
            "image": ["clean/doc_001.png"] * 2,
            "txt": ["clean/doc_001.txt"] * 2,
        }
    )
    paths = dataclasses.replace(
        config.paths, root=tmp_path, clean_dir=tmp_path / "clean", outputs_dir=tmp_path / "outputs"
    )
    return dataclasses.replace(config, paths=paths), manifest


def _run(local, manifest, engine, label="t"):
    """Run the harness with both stores wired up, returning them."""
    store = CheckpointStore(checkpoint_path(local, label))
    texts = TranscriptStore(transcript_path(local, label))
    with store, texts:
        results = evaluate_methods(
            local,
            manifest,
            [OcrMethod("scripted_raw", engine, RAW)],
            ["doc_001"],
            show_progress=False,
            checkpoint=store,
            transcripts=texts,
        )
    return results, store, texts


# ------------------------------------------------------------- the store


def test_a_transcript_round_trips(tmp_path):
    texts = TranscriptStore(tmp_path / "t.jsonl")
    record = dict.fromkeys(TRANSCRIPT_FIELDS, None)
    record |= {
        "doc_id": "doc_001",
        "degradation": "blur",
        "level": 1,
        "method": "m",
        "engine": "e",
        "status": STATUS_OK,
        "text": "hello world",
    }
    with texts:
        texts.append(record)
    loaded = texts.load()
    assert len(loaded) == 1
    assert loaded.iloc[0]["text"] == "hello world"


def test_text_with_newlines_commas_and_quotes_survives(tmp_path):
    """Exactly why this is JSONL and not a CSV column."""
    nasty = 'line one,\n"line two"\tand\\a backslash\nINR 1,15,299.55'
    texts = TranscriptStore(tmp_path / "t.jsonl")
    base = dict.fromkeys(TRANSCRIPT_FIELDS, None)
    with texts:
        texts.append(
            base
            | {
                "doc_id": "d",
                "degradation": "none",
                "level": 0,
                "method": "m",
                "engine": "e",
                "text": nasty,
            }
        )
    assert texts.load().iloc[0]["text"] == nasty


def test_the_transcript_key_is_keyed_on_engine_not_version():
    """A transcript stays rescorable across a version bump; metrics do not."""
    assert TRANSCRIPT_KEY_COLUMNS == ("doc_id", "degradation", "level", "method", "engine")


def test_a_later_record_supersedes_an_earlier_one(tmp_path):
    texts = TranscriptStore(tmp_path / "t.jsonl")
    base = dict.fromkeys(TRANSCRIPT_FIELDS, None) | {
        "doc_id": "d",
        "degradation": "none",
        "level": 0,
        "method": "m",
        "engine": "e",
    }
    with texts:
        texts.append(base | {"text": "first"})
        texts.append(base | {"text": "second"})
    loaded = texts.load()
    assert len(loaded) == 1
    assert loaded.iloc[0]["text"] == "second"


def test_a_truncated_final_line_loses_only_itself(tmp_path):
    """Append-only and flushed per record, so only the last line can be torn."""
    path = tmp_path / "t.jsonl"
    good = json.dumps(
        dict.fromkeys(TRANSCRIPT_FIELDS, None)
        | {
            "doc_id": "d",
            "degradation": "none",
            "level": 0,
            "method": "m",
            "engine": "e",
            "text": "kept",
        }
    )
    path.write_text(good + "\n" + '{"doc_id": "d2", "deg', encoding="utf-8")
    loaded = TranscriptStore(path).load()
    assert len(loaded) == 1
    assert loaded.iloc[0]["text"] == "kept"


def test_an_absent_transcript_file_loads_empty(tmp_path):
    loaded = TranscriptStore(tmp_path / "missing.jsonl").load()
    assert loaded.empty
    assert tuple(loaded.columns) == TRANSCRIPT_FIELDS


def test_transcripts_live_beside_the_checkpoint_under_outputs(config):
    assert transcript_path(config, "x").parent == checkpoint_path(config, "x").parent
    assert transcript_path(config, "x").is_relative_to(config.paths.outputs_dir)


# ------------------------------------------------- written during a real run


def test_a_run_stores_one_transcript_per_call(corpus):
    local, manifest = corpus
    results, _, texts = _run(local, manifest, ScriptedEngine())
    stored = texts.load()
    assert len(stored) == len(results) == 2
    assert set(stored["text"]) == {REFERENCE}
    assert stored["mean_confidence"].tolist() == [77.0, 77.0]
    expected_words = len(REFERENCE.split())
    assert stored["n_words"].tolist() == [expected_words, expected_words]


def test_a_failed_call_still_leaves_a_transcript_record(corpus):
    """The failure must be visible in both files, not just one."""
    local, manifest = corpus
    _, _, texts = _run(local, manifest, BrokenEngine())
    stored = texts.load()
    assert len(stored) == 2
    assert set(stored["status"]) == {STATUS_ERROR}
    assert set(stored["text"]) == {""}


def test_the_metrics_csv_schema_is_unchanged_by_transcript_storage(corpus):
    local, manifest = corpus
    results, store, _ = _run(local, manifest, ScriptedEngine())
    assert tuple(results.columns) == RESULT_COLUMNS
    assert tuple(store.load().columns) == RESULT_COLUMNS
    assert "text" not in RESULT_COLUMNS


def test_resume_still_skips_completed_calls_with_transcripts_on(corpus):
    local, manifest = corpus
    engine = ScriptedEngine()
    _run(local, manifest, engine)
    assert engine.calls == 2
    _run(local, manifest, engine)
    assert engine.calls == 2, "the resumed run called the engine again"


def test_resume_does_not_duplicate_transcripts(corpus):
    local, manifest = corpus
    engine = ScriptedEngine()
    _run(local, manifest, engine)
    _, _, texts = _run(local, manifest, engine)
    assert len(texts.load()) == 2


# -------------------------------------------------------------- rescoring


def test_rescoring_corrects_cer_after_the_reference_is_fixed(corpus):
    """The 247-call scenario, in miniature."""
    local, manifest = corpus
    # Scored against a wrong reference: the engine read the page correctly but
    # the ground truth described a different document.
    wrong = local.paths.clean_dir / "doc_001.txt"
    wrong.write_text("COMPLETELY DIFFERENT TEXT ON THE PAGE", encoding="utf-8")
    results, store, texts = _run(local, manifest, ScriptedEngine())
    assert (results["cer"] > 0.5).all(), "setup failed: the wrong reference should score badly"

    # The reference is corrected. No OCR is re-run.
    wrong.write_text(REFERENCE, encoding="utf-8")
    engine_calls_before = 2
    rescored = rescore_from_transcripts(local, manifest, texts.load(), store.load())
    assert len(rescored) == 2
    assert (rescored["cer"] == 0.0).all()
    assert (rescored["field_accuracy"] == 1.0).all()
    assert engine_calls_before == 2


def test_rescoring_calls_no_engine(corpus):
    local, manifest = corpus
    engine = ScriptedEngine()
    _, store, texts = _run(local, manifest, engine)
    calls = engine.calls
    rescore_from_transcripts(local, manifest, texts.load(), store.load())
    assert engine.calls == calls, "rescoring must not read a page"


def test_rescoring_keeps_the_declared_schema(corpus):
    local, manifest = corpus
    _, store, texts = _run(local, manifest, ScriptedEngine())
    rescored = rescore_from_transcripts(local, manifest, texts.load(), store.load())
    assert tuple(rescored.columns) == RESULT_COLUMNS


def test_rescoring_carries_timings_across_rather_than_inventing_them(corpus):
    local, manifest = corpus
    _, store, texts = _run(local, manifest, ScriptedEngine())
    before = store.load()
    rescored = rescore_from_transcripts(local, manifest, texts.load(), before)
    merged = rescored.merge(
        before[["doc_id", "degradation", "level", "method", "ocr_ms"]],
        on=["doc_id", "degradation", "level", "method"],
        suffixes=("", "_orig"),
    )
    assert (merged["ocr_ms"] == merged["ocr_ms_orig"]).all()


def test_timings_are_nan_when_the_original_run_left_none(corpus):
    """A rescore does no OCR, so it has no runtime of its own to report."""
    local, manifest = corpus
    _, _, texts = _run(local, manifest, ScriptedEngine())
    rescored = rescore_from_transcripts(local, manifest, texts.load(), previous=None)
    assert rescored["ocr_ms"].isna().all()
    assert rescored["runtime_ms"].isna().all()


def test_a_failed_call_rescores_to_nan_not_to_zero(corpus):
    local, manifest = corpus
    _, store, texts = _run(local, manifest, BrokenEngine())
    rescored = rescore_from_transcripts(local, manifest, texts.load(), store.load())
    assert rescored["cer"].isna().all()
    assert set(rescored["status"]) == {STATUS_ERROR}


def test_rescoring_a_narrower_scope_returns_only_that_scope(corpus):
    local, manifest = corpus
    _, store, texts = _run(local, manifest, ScriptedEngine())
    narrow = manifest[manifest["degradation"] == "none"]
    rescored = rescore_from_transcripts(local, narrow, texts.load(), store.load())
    assert len(rescored) == 1
    assert rescored.iloc[0]["degradation"] == "none"


def test_rescoring_nothing_returns_an_empty_frame(corpus):
    local, manifest = corpus
    empty = TranscriptStore(local.paths.outputs_dir / "none.jsonl").load()
    assert rescore_from_transcripts(local, manifest, empty).empty


def test_transcripts_from_a_different_dataset_are_refused(corpus):
    """Silently rescoring zero rows would look like a clean result."""
    local, manifest = corpus
    _, store, texts = _run(local, manifest, ScriptedEngine())
    stored = texts.load()
    stored["doc_id"] = "doc_999"
    with pytest.raises(ValueError, match="different datasets"):
        rescore_from_transcripts(local, manifest, stored, store.load())


def test_the_rewritten_checkpoint_is_what_a_resume_then_sees(corpus):
    """Rescore then resume has to compose, or the 247 calls stay lost."""
    local, manifest = corpus
    wrong = local.paths.clean_dir / "doc_001.txt"
    wrong.write_text("WRONG REFERENCE", encoding="utf-8")
    engine = ScriptedEngine()
    _, store, texts = _run(local, manifest, engine)

    wrong.write_text(REFERENCE, encoding="utf-8")
    rescored = rescore_from_transcripts(local, manifest, texts.load(), store.load())
    store.replace_all(rescored)

    reloaded = store.load()
    assert (reloaded["cer"] == 0.0).all()
    results, _, _ = _run(local, manifest, engine)
    assert engine.calls == 2, "a rescored call must not be re-run"
    assert (results["cer"] == 0.0).all()


def test_replace_all_leaves_no_partial_file_behind(corpus):
    local, manifest = corpus
    _, store, _ = _run(local, manifest, ScriptedEngine())
    store.replace_all(store.load())
    assert store.path.is_file()
    assert not store.path.with_suffix(store.path.suffix + ".tmp").exists()

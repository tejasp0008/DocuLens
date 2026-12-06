"""The resumable OCR comparison: checkpoints, timeouts, scope flags, analysis.

Every test here is offline and uses a fake engine, because the behaviour under
test is the harness's and not any recogniser's. The one thing a fake engine
cannot fake is *cost*, which is why the timing probe is tested for its shape
and arithmetic rather than for its numbers.
"""

from __future__ import annotations

import dataclasses
import json
import time

import numpy as np
import pandas as pd
import pytest

from doculens.eval.ocr_compare import (
    CONFIDENCE_RANGE_INFORMATIVE,
    KEY_COLUMNS,
    RAW,
    RESULT_COLUMNS,
    STATUS_ERROR,
    STATUS_OK,
    STATUS_TIMEOUT,
    CheckpointStore,
    OcrCallTimeout,
    OcrMethod,
    call_timeout,
    checkpoint_path,
    compare_with_v1,
    confidence_tracks_cer,
    evaluate_methods,
    filter_conditions,
    ok_rows,
    parse_conditions,
    row_key,
    summarise,
    summarise_confidence,
    v1_disagreements,
)
from doculens.eval.ocr_timing import (
    MethodTiming,
    probe_methods,
    project,
    sample_resources,
    timing_frame,
    warm_engines,
)
from doculens.ocr.base import OCRError, OCRResult, WordBox

FIELDS = {"policy_number": "POL-MH-2025-000001", "total_amount": "INR 1,15,299.55"}
TRANSCRIPT = " ".join(FIELDS.values())


class CountingEngine:
    """Counts its calls, so a test can prove a resumed run did not repeat work."""

    def __init__(
        self, text: str = TRANSCRIPT, name: str = "counting", version: str = "1.0"
    ) -> None:
        self.text = text
        self.name = name
        self._version = version
        self.calls = 0

    def read(self, image):
        return self.read_detailed(image, include_words=False).text

    def read_detailed(self, image, include_words: bool = True):
        assert isinstance(image, np.ndarray)
        self.calls += 1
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
            engine_version=self._version,
        )

    def version(self) -> str:
        return self._version


class SlowEngine(CountingEngine):
    """Blocks for longer than any sane per-call budget."""

    def read_detailed(self, image, include_words: bool = True):
        self.calls += 1
        time.sleep(5.0)
        raise AssertionError("the timeout should have fired before this line")


class BrokenEngine(CountingEngine):
    """Fails the way a missing binary or a corrupt model would."""

    def read_detailed(self, image, include_words: bool = True):
        self.calls += 1
        raise OCRError("engine exploded")


@pytest.fixture
def corpus(tmp_path, config, tiny_page):
    """Write a four-condition, one-document manifest with real files on disk."""
    import cv2

    (tmp_path / "clean").mkdir()
    cv2.imwrite(str(tmp_path / "clean" / "doc_001.png"), tiny_page)
    (tmp_path / "clean" / "doc_001.txt").write_text(TRANSCRIPT, encoding="utf-8")
    (tmp_path / "clean" / "doc_001.json").write_text(
        json.dumps({"doc_id": "doc_001", "fields": FIELDS}), encoding="utf-8"
    )
    rows = [("none", 0), ("blur", 1), ("blur", 3), ("skew", 1)]
    manifest = pd.DataFrame(
        {
            "doc_id": ["doc_001"] * len(rows),
            "doc_type": ["invoice"] * len(rows),
            "split": ["test"] * len(rows),
            "degradation": [d for d, _ in rows],
            "level": [level for _, level in rows],
            "image": ["clean/doc_001.png"] * len(rows),
            "txt": ["clean/doc_001.txt"] * len(rows),
        }
    )
    paths = dataclasses.replace(
        config.paths, root=tmp_path, clean_dir=tmp_path / "clean", outputs_dir=tmp_path / "outputs"
    )
    return dataclasses.replace(config, paths=paths), manifest


# ------------------------------------------------------------- scope flags


def test_a_bare_degradation_name_means_every_severity():
    assert parse_conditions(["blur"]) == (("blur", None),)


def test_a_name_and_level_selects_one_severity():
    assert parse_conditions(["blur:3", "none:0"]) == (("blur", 3), ("none", 0))


def test_no_conditions_means_every_condition():
    assert parse_conditions(None) == ()
    assert parse_conditions([]) == ()


@pytest.mark.parametrize("bad", ["blur:x", ":1", "blur:1.5"])
def test_a_malformed_condition_is_refused(bad):
    with pytest.raises(ValueError, match="malformed condition"):
        parse_conditions([bad])


def test_conditions_filter_the_manifest(corpus):
    _, manifest = corpus
    selected = filter_conditions(manifest, parse_conditions(["none", "blur:3"]))
    assert sorted(zip(selected["degradation"], selected["level"], strict=True)) == [
        ("blur", 3),
        ("none", 0),
    ]


def test_an_empty_selection_is_refused_and_lists_what_exists(corpus):
    """An empty frame would yield a table of NaN that reads like a result."""
    _, manifest = corpus
    with pytest.raises(ValueError, match="available: "):
        filter_conditions(manifest, parse_conditions(["fog"]))


# -------------------------------------------------------------- checkpoint


def test_the_resume_key_carries_the_engine_version():
    """Two builds of one engine are not interchangeable numbers."""
    assert "engine_version" in KEY_COLUMNS
    row = {
        "doc_id": "doc_001",
        "degradation": "blur",
        "level": 1,
        "method": "m",
        "engine_version": "9.9",
    }
    assert row_key(row) == ("doc_001", "blur", 1, "m", "9.9")


def test_a_checkpoint_round_trips(tmp_path):
    store = CheckpointStore(tmp_path / "ck.csv")
    row = dict.fromkeys(RESULT_COLUMNS, 0)
    row |= {
        "doc_id": "doc_001",
        "degradation": "blur",
        "level": 1,
        "method": "m",
        "engine_version": "1.0",
        "status": STATUS_OK,
    }
    with store:
        store.append(row)
    loaded = store.load()
    assert len(loaded) == 1
    assert row_key(loaded.iloc[0]) == ("doc_001", "blur", 1, "m", "1.0")


def test_a_rerun_of_the_same_cell_supersedes_the_earlier_one(tmp_path):
    """Re-running a timed-out call has to replace it, not duplicate it."""
    store = CheckpointStore(tmp_path / "ck.csv")
    base = dict.fromkeys(RESULT_COLUMNS, 0)
    base |= {
        "doc_id": "doc_001",
        "degradation": "blur",
        "level": 1,
        "method": "m",
        "engine_version": "1.0",
    }
    with store:
        store.append(base | {"status": STATUS_TIMEOUT})
        store.append(base | {"status": STATUS_OK, "cer": 0.25})
    loaded = store.load()
    assert len(loaded) == 1
    assert loaded.iloc[0]["status"] == STATUS_OK
    assert loaded.iloc[0]["cer"] == 0.25


def test_a_checkpoint_from_another_schema_is_discarded_not_merged(tmp_path):
    path = tmp_path / "ck.csv"
    path.write_text("doc_id,cer\ndoc_001,0.1\n", encoding="utf-8")
    loaded = CheckpointStore(path).load()
    assert loaded.empty
    assert tuple(loaded.columns) == RESULT_COLUMNS


def test_a_corrupt_checkpoint_is_survivable(tmp_path):
    path = tmp_path / "ck.csv"
    path.write_bytes(b"\x00\x01 not,a,csv\n\x00")
    assert CheckpointStore(path).load().empty


def test_the_checkpoint_lives_under_outputs_which_is_gitignored(config):
    assert checkpoint_path(config, "x").is_relative_to(config.paths.outputs_dir)


# ------------------------------------------------------------------ resume


def test_a_resumed_run_does_no_work_twice(corpus):
    local, manifest = corpus
    engine = CountingEngine()
    method = OcrMethod("counting_raw", engine, RAW)
    store = CheckpointStore(checkpoint_path(local, "test"))

    with store:
        first = evaluate_methods(
            local, manifest, [method], ["doc_001"], show_progress=False, checkpoint=store
        )
    assert engine.calls == len(manifest)

    with CheckpointStore(store.path) as reopened:
        second = evaluate_methods(
            local, manifest, [method], ["doc_001"], show_progress=False, checkpoint=reopened
        )
    assert engine.calls == len(manifest), "the resumed run called the engine again"
    pd.testing.assert_frame_equal(
        first.drop(columns=["runtime_ms", "preprocess_ms", "ocr_ms"]),
        second.drop(columns=["runtime_ms", "preprocess_ms", "ocr_ms"]),
        check_dtype=False,
    )


def test_a_partial_checkpoint_only_runs_what_is_missing(corpus):
    local, manifest = corpus
    engine = CountingEngine()
    method = OcrMethod("counting_raw", engine, RAW)
    store = CheckpointStore(checkpoint_path(local, "partial"))

    with store:
        evaluate_methods(
            local, manifest.head(2), [method], ["doc_001"], show_progress=False, checkpoint=store
        )
    assert engine.calls == 2

    with CheckpointStore(store.path) as reopened:
        full = evaluate_methods(
            local, manifest, [method], ["doc_001"], show_progress=False, checkpoint=reopened
        )
    assert engine.calls == len(manifest)
    assert len(full) == len(manifest)


def test_a_new_engine_version_reruns_its_rows(corpus):
    """An upgrade must not leave two engines' numbers in one table."""
    local, manifest = corpus
    old = CountingEngine(version="1.0")
    store = CheckpointStore(checkpoint_path(local, "version"))
    with store:
        evaluate_methods(
            local,
            manifest,
            [OcrMethod("counting_raw", old, RAW)],
            ["doc_001"],
            show_progress=False,
            checkpoint=store,
        )

    new = CountingEngine(version="2.0")
    with CheckpointStore(store.path) as reopened:
        results = evaluate_methods(
            local,
            manifest,
            [OcrMethod("counting_raw", new, RAW)],
            ["doc_001"],
            show_progress=False,
            checkpoint=reopened,
        )
    assert new.calls == len(manifest)
    assert set(results["engine_version"]) == {"2.0"}


def test_rows_from_a_wider_earlier_run_are_not_smuggled_in(corpus):
    """A narrowed scope must report its own scope, not whatever is on disk."""
    local, manifest = corpus
    engine = CountingEngine()
    method = OcrMethod("counting_raw", engine, RAW)
    store = CheckpointStore(checkpoint_path(local, "scope"))
    with store:
        evaluate_methods(
            local, manifest, [method], ["doc_001"], show_progress=False, checkpoint=store
        )

    narrow = filter_conditions(manifest, parse_conditions(["none"]))
    with CheckpointStore(store.path) as reopened:
        results = evaluate_methods(
            local, narrow, [method], ["doc_001"], show_progress=False, checkpoint=reopened
        )
    assert len(results) == 1
    assert results.iloc[0]["degradation"] == "none"


def test_without_a_checkpoint_nothing_is_written_or_skipped(corpus, tmp_path):
    local, manifest = corpus
    engine = CountingEngine()
    method = OcrMethod("counting_raw", engine, RAW)
    for _ in range(2):
        evaluate_methods(local, manifest, [method], ["doc_001"], show_progress=False)
    assert engine.calls == 2 * len(manifest)
    assert not (local.paths.outputs_dir / "ocr_eval").exists()


# ----------------------------------------------------------------- timeout


def test_the_timeout_context_raises_and_disarms():
    with pytest.raises(OcrCallTimeout), call_timeout(0.1):
        time.sleep(2.0)
    # The timer must be disarmed on the way out, or the next unguarded block
    # inherits an alarm it never asked for.
    with call_timeout(None):
        time.sleep(0.2)


def test_a_timed_out_call_is_recorded_not_dropped(corpus):
    """A dropped row would shrink the sample and move every mean silently."""
    local, manifest = corpus
    slow = SlowEngine()
    results = evaluate_methods(
        local,
        manifest.head(1),
        [OcrMethod("slow_raw", slow, RAW)],
        ["doc_001"],
        show_progress=False,
        timeout_s=0.2,
    )
    assert len(results) == 1
    assert results.iloc[0]["status"] == STATUS_TIMEOUT
    assert pd.isna(results.iloc[0]["cer"])


def test_an_engine_failure_is_recorded_not_raised(corpus):
    local, manifest = corpus
    results = evaluate_methods(
        local,
        manifest.head(1),
        [OcrMethod("broken_raw", BrokenEngine(), RAW)],
        ["doc_001"],
        show_progress=False,
    )
    assert results.iloc[0]["status"] == STATUS_ERROR
    assert pd.isna(results.iloc[0]["wer"])


def test_failed_calls_are_excluded_from_the_means_and_counted(corpus):
    local, manifest = corpus
    results = evaluate_methods(
        local,
        manifest.head(2),
        [OcrMethod("good_raw", CountingEngine(), RAW), OcrMethod("bad_raw", BrokenEngine(), RAW)],
        ["doc_001"],
        show_progress=False,
    )
    overall = summarise(results)
    bad = overall[overall["method"] == "bad_raw"].iloc[0]
    good = overall[overall["method"] == "good_raw"].iloc[0]
    assert bad["n"] == 0 and bad["n_failed"] == 2
    assert good["n"] == 2 and good["n_failed"] == 0
    assert good["cer_mean"] == 0.0


def test_a_failed_call_does_not_count_as_a_perfect_read(corpus):
    """NaN rather than zero: a zero CER on a failure reads as a perfect page."""
    local, manifest = corpus
    results = evaluate_methods(
        local,
        manifest.head(1),
        [OcrMethod("bad_raw", BrokenEngine(), RAW)],
        ["doc_001"],
        show_progress=False,
    )
    assert ok_rows(results).empty
    assert pd.isna(summarise(results).iloc[0]["cer_mean"])


def test_a_results_frame_without_a_status_column_still_summarises():
    """Older result files predate the column and must keep reading."""
    frame = pd.DataFrame({"cer": [0.1], "method": ["m"]})
    assert len(ok_rows(frame)) == 1


# -------------------------------------------------- confidence vs accuracy


def _conf_frame(pairs: list[tuple[str, int, float, float]]) -> pd.DataFrame:
    """Build a minimal results frame of (degradation, level, confidence, cer)."""
    return pd.DataFrame(
        {
            "degradation": [d for d, _, _, _ in pairs],
            "level": [level for _, level, _, _ in pairs],
            "method": ["m"] * len(pairs),
            "mean_confidence": [c for _, _, c, _ in pairs],
            "cer": [e for _, _, _, e in pairs],
            "field_accuracy": [1.0] * len(pairs),
            "status": [STATUS_OK] * len(pairs),
        }
    )


def test_confidence_summary_is_per_degradation_and_severity(corpus):
    local, manifest = corpus
    results = evaluate_methods(
        local,
        manifest,
        [OcrMethod("counting_raw", CountingEngine(), RAW)],
        ["doc_001"],
        show_progress=False,
    )
    table = summarise_confidence(results)
    assert set(table.columns) >= {"degradation", "level", "method", "mean_confidence", "cer_mean"}
    assert len(table) == len(manifest)


def test_confidence_that_falls_as_error_rises_is_informative():
    frame = _conf_frame([("none", 0, 95.0, 0.01), ("blur", 1, 80.0, 0.10), ("blur", 3, 55.0, 0.40)])
    check = confidence_tracks_cer(frame)[0]
    assert check.rho_cells == pytest.approx(-1.0)
    assert check.informative
    assert check.verdict == "tracks CER"


def test_confidence_that_barely_moves_is_reported_as_flat():
    """The agent workflow rule needs separation, not just a monotone trend."""
    frame = _conf_frame([("none", 0, 93.2, 0.01), ("blur", 1, 93.0, 0.10), ("blur", 3, 92.8, 0.40)])
    check = confidence_tracks_cer(frame)[0]
    assert check.rho_cells == pytest.approx(-1.0)
    assert check.confidence_range < CONFIDENCE_RANGE_INFORMATIVE
    assert not check.informative
    assert "flat" in check.verdict


def test_confidence_that_moves_the_wrong_way_is_not_informative():
    frame = _conf_frame([("none", 0, 55.0, 0.01), ("blur", 1, 75.0, 0.10), ("blur", 3, 95.0, 0.40)])
    check = confidence_tracks_cer(frame)[0]
    assert check.rho_cells > 0
    assert not check.informative
    assert "does not track" in check.verdict


def test_a_method_with_one_condition_is_skipped_not_guessed():
    assert confidence_tracks_cer(_conf_frame([("none", 0, 90.0, 0.01)])) == []


def test_a_method_reporting_no_confidence_is_skipped():
    frame = _conf_frame([("none", 0, 90.0, 0.01), ("blur", 1, 80.0, 0.1)])
    frame["mean_confidence"] = None
    assert confidence_tracks_cer(frame) == []


# ------------------------------------------------------- the v1 regression


def _v1_frame(cer: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": ["doc_001"],
            "degradation": ["blur"],
            "level": [1],
            "method": ["baseline_raw"],
            "cer": [cer],
            "wer": [0.0],
        }
    )


def _mine(cer: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "doc_id": ["doc_001"],
            "degradation": ["blur"],
            "level": [1],
            "method": ["tesseract_raw"],
            "cer": [cer],
            "wer": [0.0],
            "status": [STATUS_OK],
        }
    )


def test_tesseract_raw_is_matched_against_v1s_baseline_raw():
    comparison = compare_with_v1(_mine(0.25), _v1_frame(0.25))
    assert comparison.iloc[0]["v1_method"] == "baseline_raw"
    assert comparison.iloc[0]["cer_delta"] == 0.0
    assert v1_disagreements(comparison).empty


def test_a_moved_tesseract_cell_is_reported_not_tolerated():
    comparison = compare_with_v1(_mine(0.30), _v1_frame(0.25))
    off = v1_disagreements(comparison)
    assert len(off) == 1
    assert off.iloc[0]["cer_delta"] == pytest.approx(0.05)


def test_a_difference_below_the_tolerance_counts_as_agreement():
    comparison = compare_with_v1(_mine(0.25 + 1e-12), _v1_frame(0.25))
    assert v1_disagreements(comparison).empty


def test_paddle_rows_have_no_v1_counterpart_and_are_left_out():
    mine = _mine(0.25)
    mine["method"] = "paddleocr_raw"
    assert compare_with_v1(mine, _v1_frame(0.25)).empty


# --------------------------------------------------------- the timing probe


def test_resource_sampling_sees_cpu_and_memory():
    before = sample_resources()
    sum(i * i for i in range(200_000))
    after = sample_resources()
    assert after.cpu_total >= before.cpu_total
    assert after.max_rss_bytes > 1024 * 1024, "peak RSS looks like the wrong unit"


def test_the_probe_times_every_method_over_the_same_images(corpus):
    local, manifest = corpus
    engines = [CountingEngine(name="a"), CountingEngine(name="b")]
    methods = [OcrMethod(f"{e.name}_raw", e, RAW) for e in engines]
    timings = probe_methods(local, manifest, methods, n_images=3)
    assert [t.method for t in timings] == ["a_raw", "b_raw"]
    assert all(t.n_calls == 3 for t in timings)
    # 3 timed calls plus the one warm-up each engine gets before anything is
    # timed, so a subprocess engine is measured at the memory footprint it will
    # really fork from. The warm-up is excluded from n_calls above.
    assert all(e.calls == 4 for e in engines)
    assert all(t.seconds_per_call >= 0 for t in timings)


def test_every_engine_is_warmed_once_before_timing(corpus):
    """Warm-up is per engine, not per method.

    Two methods differing only in preprocessing share one engine object, and
    loading a PaddleOCR model twice would cost a second model load for nothing.
    """
    _, _ = corpus
    shared = CountingEngine(name="shared")
    other = CountingEngine(name="other")
    methods = [
        OcrMethod("shared_raw", shared, RAW),
        OcrMethod("shared_pipeline", shared, "pipeline_full"),
        OcrMethod("other_raw", other, RAW),
    ]
    warmed = warm_engines(methods, np.zeros((8, 8), dtype=np.uint8))
    assert warmed == {"shared", "other"}
    assert shared.calls == 1, "a shared engine must be warmed once, not per method"
    assert other.calls == 1


def test_a_warm_up_failure_does_not_abort_the_probe(corpus):
    """The real call will report it as a row with a status; warming must not raise."""
    warmed = warm_engines(
        [OcrMethod("broken_raw", BrokenEngine(), RAW)], np.zeros((8, 8), dtype=np.uint8)
    )
    assert warmed == {"counting"}


def test_warm_up_calls_are_not_counted_in_the_reported_timings(corpus):
    """The reported n must be the timed sample, not the sample plus the warm-up."""
    local, manifest = corpus
    engine = CountingEngine(name="a")
    methods = [OcrMethod("a_raw", engine, RAW)]
    timings = probe_methods(local, manifest, methods, n_images=3)
    assert timings[0].n_calls == 3
    # 3 timed + exactly 1 warm-up.
    assert engine.calls == 4


def test_the_probe_refuses_an_empty_scope(corpus):
    local, manifest = corpus
    with pytest.raises(ValueError, match="no manifest rows"):
        probe_methods(local, manifest.head(0), [], n_images=1)


def test_the_probe_refuses_a_non_positive_sample(corpus):
    local, manifest = corpus
    with pytest.raises(ValueError, match="at least 1"):
        probe_methods(local, manifest, [], n_images=0)


def _timing(method: str, seconds: float) -> MethodTiming:
    return MethodTiming(
        method=method,
        engine="e",
        engine_version="1",
        preprocessing=RAW,
        n_calls=5,
        seconds_per_call=seconds,
        seconds_per_call_min=seconds,
        seconds_per_call_max=seconds,
        cpu_seconds_per_call=seconds,
        cpu_utilisation=1.0,
        peak_rss_bytes=1,
        rss_growth_bytes=0,
    )


def test_each_method_is_charged_at_its_own_rate():
    """A blended rate would be wrong for both a 2 s and a 7 s engine."""
    projection = project([_timing("fast", 2.0), _timing("slow", 7.0)], n_images=100)
    assert projection.seconds == pytest.approx(900.0)
    assert projection.n_calls == 200
    assert projection.probe_calls == 10


def test_the_projection_states_the_sample_it_came_from():
    described = project([_timing("slow", 7.0)], n_images=288).describe()
    assert "288 images" in described
    assert "from 5 timed calls" in described
    assert "0h 33m" in described


def test_projecting_from_nothing_is_refused():
    with pytest.raises(ValueError, match="empty set of timings"):
        project([], n_images=10)


def test_the_timing_table_names_the_sample_size_per_row():
    table = timing_frame([_timing("fast", 2.0)])
    assert table.iloc[0]["n"] == 5
    assert set(table.columns) >= {"s_per_call", "cpu_s_per_call", "peak_rss_mb"}

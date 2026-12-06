"""The committed v1 numbers must still be reproducible from the corpus on disk.

This is the check that would have caught the generator's wall-clock defect
several development stages earlier, and it is a test rather than a one-off script so it
cannot quietly lapse again.

**Why it compares what it compares.** the data hardening verified that the current
generator produced byte-identical output to the generator at tag `v1-dip` —
both run on the same day, against each other. Two implementations agreeing
says nothing when both read the same wall clock, and in fact both were wrong
together: neither matched the data actually committed to `results/` on
2026-11-10.

So this test compares against the artefacts instead. v1 stored both its
transcripts (`results/predictions.csv`) and its scores
(`results/results_long.csv`). Re-scoring the stored transcript against the
reference text now on disk isolates the ground truth: the transcript is fixed,
the metric function is fixed, so if a committed CER does not come back, the
corpus has moved. No OCR engine is involved, which is also why this is fast
enough to live in the ordinary suite.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from doculens.eval.metrics import score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_LONG = PROJECT_ROOT / "results" / "results_long.csv"
PREDICTIONS = PROJECT_ROOT / "results" / "predictions.csv"

TOLERANCE = 1e-9
"""The same tolerance every other v1 reproduction claim in this project uses."""


@pytest.fixture(scope="module")
def v1_artefacts(config):
    """Load v1's committed scores and transcripts, or skip.

    Skipped on a fresh clone that has not generated `data/`, so the suite still
    passes for someone who only wants to read the code. It is **not** skipped
    merely because the numbers disagree -- that is the failure this exists for.
    """
    if not RESULTS_LONG.is_file() or not PREDICTIONS.is_file():
        pytest.skip("committed v1 results are absent")
    if not config.paths.clean_dir.is_dir():
        pytest.skip("data/clean has not been generated; run `make data`")

    scores = pd.read_csv(RESULTS_LONG)
    transcripts = pd.read_csv(PREDICTIONS).fillna({"text": ""})
    missing = [
        doc
        for doc in scores["doc_id"].unique()
        if not (config.paths.clean_dir / f"{doc}.txt").is_file()
    ]
    if missing:
        pytest.skip(f"ground truth absent for {len(missing)} document(s); run `make data`")
    return scores, transcripts


@pytest.fixture(scope="module")
def rescored(config, v1_artefacts):
    """Re-score every committed v1 row from its stored transcript."""
    scores, transcripts = v1_artefacts
    stored = {
        (row.doc_id, row.degradation, row.level, row.method): str(row.text)
        for row in transcripts.itertuples(index=False)
    }
    references: dict[str, str] = {}
    rows = []
    for row in scores.itertuples(index=False):
        key = (row.doc_id, row.degradation, row.level, row.method)
        if key not in stored:
            continue
        if row.doc_id not in references:
            references[row.doc_id] = (config.paths.clean_dir / f"{row.doc_id}.txt").read_text(
                encoding="utf-8"
            )
        cer, wer = score(references[row.doc_id], stored[key], config.eval.normalisation)
        rows.append(
            {
                "doc_id": row.doc_id,
                "degradation": row.degradation,
                "level": row.level,
                "method": row.method,
                "cer_committed": row.cer,
                "cer_now": cer,
                "wer_committed": row.wer,
                "wer_now": wer,
            }
        )
    return pd.DataFrame(rows)


def test_every_committed_v1_row_has_a_stored_transcript(v1_artefacts, rescored):
    """The guard against this test passing by comparing nothing.

    A sliced `predictions.csv` would make every assertion below vacuous, so the
    row count is pinned to the committed scores.
    """
    scores, _ = v1_artefacts
    assert len(rescored) == len(scores), (
        f"only {len(rescored)} of {len(scores)} committed rows could be re-scored; "
        "predictions.csv and results_long.csv have diverged"
    )
    assert len(rescored) > 0


def test_the_committed_v1_cer_reproduces_from_the_corpus_on_disk(rescored):
    """The headline gate: 1440/1440 rows within 1e-9.

    If this fails, `data/clean` no longer describes the pages v1 was scored on.
    The usual cause is `data.reference_date` having moved, which regenerates a
    different corpus; it is pinned to 2026-11-10 for exactly this reason.
    """
    delta = (rescored["cer_now"] - rescored["cer_committed"]).abs()
    off = rescored[delta > TOLERANCE]
    assert off.empty, (
        f"{len(off)} of {len(rescored)} committed CER rows no longer reproduce "
        f"(worst delta {delta.max():.9f}). data/clean does not match the corpus "
        "the committed results were computed on; check data.reference_date.\n"
        + off.head(5).to_string(index=False)
    )


def test_the_committed_v1_wer_reproduces_too(rescored):
    """CER and WER normalise differently, so agreeing on one is not agreeing."""
    delta = (rescored["wer_now"] - rescored["wer_committed"]).abs()
    off = rescored[delta > TOLERANCE]
    assert off.empty, (
        f"{len(off)} of {len(rescored)} committed WER rows no longer reproduce "
        f"(worst delta {delta.max():.9f})"
    )


def test_the_reproduction_check_can_actually_fail(config, rescored):
    """A test that only ever passes is not evidence.

    Scoring against a deliberately wrong reference must be detected, which
    proves the comparison above is sensitive to the thing it claims to guard.
    """
    sample = rescored.iloc[0]
    reference = (config.paths.clean_dir / f"{sample.doc_id}.txt").read_text(encoding="utf-8")
    corrupted = reference.replace("1", "7").replace("0", "9")
    assert corrupted != reference, "the fixture document has no digits to perturb"
    _, transcripts = pd.read_csv(RESULTS_LONG), pd.read_csv(PREDICTIONS).fillna({"text": ""})
    row = transcripts[
        (transcripts.doc_id == sample.doc_id)
        & (transcripts.degradation == sample.degradation)
        & (transcripts.level == sample.level)
        & (transcripts.method == sample.method)
    ]
    cer, _ = score(corrupted, str(row["text"].iloc[0]), config.eval.normalisation)
    assert abs(cer - sample.cer_committed) > TOLERANCE


def test_the_pinned_reference_date_is_the_one_v1_was_built_on(config):
    """Pinning a different day silently replaces the dataset.

    Recorded as a test because the value is load-bearing: every number in
    `results/` belongs to the corpus this date generates, and 2026-11-10 is the
    only date that reproduces the committed ones.
    """
    import datetime as dt

    assert config.data.reference_date == dt.date(2026, 11, 10)

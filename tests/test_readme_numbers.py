"""The README's headline numbers must be recomputable from `results/`.

The README is the most-read document here, and its headline table is the one
figure anyone will quote. Two other documents in this project have already been
found reporting numbers no file contained -- the model card's per-condition
table, and a `0.0167` in the write-up where the computed value is `0.0166` --
so the table is checked against `results_long.csv` rather than trusted.

**Why this is a claim-by-claim check and not a bulk audit.** The first attempt
at this swept every decimal in a document and asked whether it appeared
*anywhere* among the aggregates of every result file. That set is large enough
that almost any four-decimal value matches something by coincidence, and the
known-wrong `0.0167` sailed through it. A permissive audit returning "all
figures traceable" is worse than no audit, because it reads like evidence. Each
assertion below names one claim and recomputes exactly that claim.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
README = PROJECT_ROOT / "README.md"
RESULTS_LONG = PROJECT_ROOT / "results" / "results_long.csv"

QUOTED_DECIMALS = 4
TOLERANCE = 5e-5
"""Half a unit in the last quoted place, so 0.0166 and 0.0167 are not equal."""


@pytest.fixture(scope="module")
def readme() -> str:
    """The README's text."""
    if not README.is_file():
        pytest.skip("README.md is absent")
    return README.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def results() -> pd.DataFrame:
    """v1's committed long-format results."""
    if not RESULTS_LONG.is_file():
        pytest.skip("results/results_long.csv is absent")
    return pd.read_csv(RESULTS_LONG)


@pytest.fixture(scope="module")
def headline(readme: str) -> dict[str, tuple[float, float]]:
    """Parse the headline table into {method: (cer, wer)}."""
    parsed: dict[str, tuple[float, float]] = {}
    pattern = re.compile(
        r"^\|\s*\*{0,2}`(?P<method>[a-z_]+)`\*{0,2}[^|]*\|\s*\*{0,2}(?P<cer>[\d.]+)\*{0,2}\s*"
        r"\|\s*\*{0,2}(?P<wer>[\d.]+)\*{0,2}\s*\|$"
    )
    start = readme.find("## Headline results")
    assert start >= 0, "the README has no headline results section"
    section = readme[start : readme.find("\n## ", start + 1)]
    for line in section.splitlines():
        match = pattern.match(line.strip())
        if match:
            parsed[match["method"]] = (float(match["cer"]), float(match["wer"]))
    return parsed


def test_the_headline_table_was_parsed_at_all(headline, results):
    """The guard against every assertion below being vacuous."""
    assert len(headline) == results["method"].nunique(), (
        f"parsed {sorted(headline)} from the README but the results carry "
        f"{sorted(results['method'].unique())}"
    )


def test_every_headline_cer_and_wer_matches_the_results(headline, results):
    """Checked cell by cell: an average can be right while a breakdown is wrong."""
    means = results.groupby("method")[["cer", "wer"]].mean()
    wrong = []
    for method, (quoted_cer, quoted_wer) in headline.items():
        assert method in means.index, f"the README quotes unknown method {method!r}"
        for quoted, column in ((quoted_cer, "cer"), (quoted_wer, "wer")):
            actual = float(means.loc[method, column])
            if abs(quoted - actual) > TOLERANCE:
                wrong.append(f"{method} {column}: README {quoted} vs {actual:.6f}")
    assert not wrong, "README headline disagrees with results_long.csv:\n  " + "\n  ".join(wrong)


def test_the_quoted_cer_reduction_is_the_one_the_results_support(readme, results):
    """The single most quotable sentence in the project."""
    match = re.search(r"\*\*Mean CER drops (\d+)%, from ([\d.]+) to ([\d.]+)\.\*\*", readme)
    assert match, "the README no longer states the headline CER reduction in the expected form"
    claimed_percent, claimed_from, claimed_to = (
        int(match[1]),
        float(match[2]),
        float(match[3]),
    )
    means = results.groupby("method")["cer"].mean()
    actual_from, actual_to = float(means["baseline_raw"]), float(means["pipeline_full"])
    assert claimed_from == pytest.approx(actual_from, abs=TOLERANCE)
    assert claimed_to == pytest.approx(actual_to, abs=TOLERANCE)
    actual_percent = (actual_from - actual_to) / actual_from * 100
    assert abs(claimed_percent - actual_percent) < 1.0, (
        f"README claims a {claimed_percent}% drop; the results give {actual_percent:.1f}%"
    )


def test_the_quoted_corpus_shape_matches_the_results(readme, results):
    """18 documents x 16 conditions x 5 methods = 1440, or the sample moved."""
    documents = results["doc_id"].nunique()
    conditions = results.groupby(["degradation", "level"]).ngroups
    methods = results["method"].nunique()
    calls = len(results)
    assert calls == documents * conditions * methods
    flat = " ".join(readme.split())
    assert f"{documents} documents × {conditions} capture conditions" in flat
    assert f"{calls} OCR calls" in flat


def test_the_readme_states_which_dataset_its_numbers_belong_to(readme):
    """A figure without its dataset is a figure about data that may not exist."""
    flat = " ".join(readme.split())
    assert "data.reference_date: 2026-11-10" in flat
    assert "Which dataset version a number belongs to" in readme


def test_the_reduction_check_can_actually_fail(results):
    """Proof the tolerance is tight enough to catch a last-digit error.

    The write-up's `0.0167` against a computed `0.0166` is exactly the size of
    mistake these tests exist to catch, so the tolerance is pinned against it
    rather than left to chance.
    """
    means = results.groupby("method")["cer"].mean()
    actual = float(means["pipeline_full"])
    assert abs((actual + 1e-4) - actual) > TOLERANCE, "tolerance is too loose to see 0.0001"

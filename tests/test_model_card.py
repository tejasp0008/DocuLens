"""Every number in the model card must be in the results file it came from.

This exists because the card drifted from its own results and nobody noticed.
Eight of the sixteen per-condition cells in the committed version never matched
`results/classifier_long.csv` at all -- not after the corpus was regenerated,
but *already*, against the very run they were written from. A hand-transcribed
table is a second source of truth, and the second one is always the one that
rots.

The project rule is "never report a number that was not computed". A document
that quotes a figure no file contains breaks that rule just as much as inventing
one, so the card's tables are parsed here and checked against the results.

The tests skip when `results/classifier_long.csv` is absent, so a clone that
has never trained a classifier still passes.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_CARD = PROJECT_ROOT / "docs" / "MODEL_CARD.md"
CLASSIFIER_LONG = PROJECT_ROOT / "results" / "classifier_long.csv"

IDENTITY_LAYOUTS = ("pan_card", "driving_licence")
CARD_NAME_TO_MODEL = {"baseline": "baseline_layout", "cnn": "cnn_resnet18"}

TOLERANCE = 5e-4
"""The card quotes three or four decimals, so agreement is to the last digit."""


@pytest.fixture(scope="module")
def card() -> str:
    """The model card's text."""
    if not MODEL_CARD.is_file():
        pytest.skip("docs/MODEL_CARD.md is absent")
    return MODEL_CARD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def results() -> pd.DataFrame:
    """The classifier results the card is supposed to be reporting."""
    if not CLASSIFIER_LONG.is_file():
        pytest.skip("results/classifier_long.csv is absent; run `make classifier`")
    frame = pd.read_csv(CLASSIFIER_LONG, dtype={"seed": str})
    if "seed" in frame.columns:
        # The card's main tables describe the baseline and the selected CNN seed (9);
        # the ten-seed statistics are tested separately below.
        frame = frame[frame["seed"].isin(["42", "9"])]
    required = {"model", "marker", "correct", "true_type", "degradation", "level"}
    missing = required - set(frame.columns)
    assert not missing, f"results file is missing {sorted(missing)}"
    return frame


def _accuracy(results: pd.DataFrame, model: str, marker: str, **filters) -> float:
    """Mean accuracy for one model and marker arm, optionally filtered."""
    subset = results[(results["model"] == model) & (results["marker"] == marker)]
    for column, value in filters.items():
        if column == "identity":
            mask = subset["true_type"].isin(IDENTITY_LAYOUTS)
            subset = subset[mask if value else ~mask]
        else:
            subset = subset[subset[column] == value]
    assert not subset.empty, f"no rows for {model}/{marker} {filters}"
    return float(subset["correct"].mean())


def _macro_f1(results: pd.DataFrame, model: str, marker: str) -> float:
    """Unweighted mean per-class F1, the definition the card reports."""
    subset = results[(results["model"] == model) & (results["marker"] == marker)]
    labels = sorted(set(subset["true_type"]) | set(subset["predicted_type"]))
    scores = []
    for label in labels:
        true_positive = ((subset.true_type == label) & (subset.predicted_type == label)).sum()
        false_positive = ((subset.true_type != label) & (subset.predicted_type == label)).sum()
        false_negative = ((subset.true_type == label) & (subset.predicted_type != label)).sum()
        precision = true_positive / (true_positive + false_positive or 1)
        recall = true_positive / (true_positive + false_negative or 1)
        scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return float(sum(scores) / len(scores))


def _section(card: str, heading: str) -> str:
    """Return the text of one section, up to the next heading of any level.

    Parsing is scoped to a section rather than run over the whole file. The
    first version of this test was not, and it happily parsed the provenance
    table as if it were the per-condition table -- a loose parser that finds
    the wrong table is worse than no test, because it fails for a reason that
    has nothing to do with the numbers.
    """
    start = card.find(heading)
    assert start >= 0, f"the model card has no section {heading!r}"
    start += len(heading)
    nxt = re.search(r"^#{1,6} ", card[start:], re.MULTILINE)
    return card[start : start + nxt.start()] if nxt else card[start:]


def _row(card: str, pattern: str) -> list[str]:
    """Return the cells of the first markdown table row matching ``pattern``."""
    match = re.search(pattern, card, re.MULTILINE)
    assert match, f"the model card has no row matching {pattern!r}"
    return [cell.strip().strip("*") for cell in match.group(0).split("|")]


# ----------------------------------------------------------- headline table


@pytest.mark.parametrize("card_name", sorted(CARD_NAME_TO_MODEL))
def test_the_headline_accuracy_and_macro_f1_match_the_results(card, results, card_name):
    model = CARD_NAME_TO_MODEL[card_name]
    section = _section(card, "## Results — test split, marker present")
    cells = _row(section, rf"^\|\s*\*{{0,2}}{card_name}(?: \(seed 9, selected\))?\*{{0,2}}\s*\|.*$")
    quoted_accuracy, quoted_f1 = float(cells[2]), float(cells[3])
    assert quoted_accuracy == pytest.approx(_accuracy(results, model, "present"), abs=TOLERANCE), (
        f"{card_name}: card says accuracy {quoted_accuracy}"
    )
    assert quoted_f1 == pytest.approx(_macro_f1(results, model, "present"), abs=TOLERANCE), (
        f"{card_name}: card says macro-F1 {quoted_f1}"
    )


def test_the_quoted_sample_size_matches_the_results(card, results):
    """560 page-conditions per marker arm, or the card is describing another run."""
    per_arm = len(results[(results["model"] == "cnn_resnet18") & (results["marker"] == "present")])
    assert f"**{per_arm} page-conditions per marker arm**" in card


# ------------------------------------------------------ per-condition table


def _card_conditions(card: str) -> dict[tuple[str, int], tuple[float, float]]:
    """Parse the 'Accuracy by condition' table into {(degradation, level): (base, cnn)}."""
    parsed: dict[tuple[str, int], tuple[float, float]] = {}
    for line in _section(card, "### Accuracy by condition").splitlines():
        if not line.startswith("| ") or "/" not in line and "none" not in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 3:
            continue
        label = cells[0]
        name = label.split()[0]
        if name == "none" and cells[1].replace(".", "").isdigit():
            parsed[("none", 0)] = (float(cells[1]), float(cells[2]))
            continue
        if "/" not in label:
            continue
        levels = [int(x) for x in re.findall(r"\d+", label)]
        base = [float(x) for x in cells[1].split("/")]
        cnn = [float(x) for x in cells[2].split("/")]
        if len(levels) == len(base) == len(cnn):
            for level, b, c in zip(levels, base, cnn, strict=True):
                parsed[(name, level)] = (b, c)
    return parsed


def test_the_per_condition_table_was_parsed_at_all(card):
    """The guard against the checks below passing on an empty parse."""
    parsed = _card_conditions(card)
    assert len(parsed) == 16, f"parsed {len(parsed)} conditions, expected 16: {sorted(parsed)}"


def test_every_per_condition_cell_matches_the_results(card, results):
    """The eight-wrong-cells regression, pinned.

    Checked cell by cell rather than on an aggregate, because the card's
    headline average was right while half the breakdown was wrong.
    """
    wrong = []
    for (degradation, level), (quoted_base, quoted_cnn) in _card_conditions(card).items():
        for quoted, model in ((quoted_base, "baseline_layout"), (quoted_cnn, "cnn_resnet18")):
            actual = _accuracy(results, model, "present", degradation=degradation, level=level)
            if abs(quoted - actual) > TOLERANCE:
                wrong.append(f"{degradation} {level} {model}: card {quoted:.3f} vs {actual:.3f}")
    assert not wrong, "model card disagrees with results/classifier_long.csv:\n  " + "\n  ".join(
        wrong
    )


# ----------------------------------------------------------- ablation table


def _card_ablation(card: str) -> dict[tuple[str, str], tuple[float, float, float]]:
    """Parse the ablation table into {(model, scope): (present, masked, gap)}."""
    parsed = {}
    pattern = re.compile(
        r"^\|\s*(baseline|cnn)\s*\|\s*([a-z ]+?)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*"
        r"\|\s*\*{0,2}([+\-]?[\d.]+)\*{0,2}\s*\|$"
    )
    for line in _section(card, "### SPECIMEN marker ablation").splitlines():
        match = pattern.match(line.strip())
        if match:
            model, scope, present, masked, gap = match.groups()
            parsed[(model, scope)] = (float(present), float(masked), float(gap))
    return parsed


def test_the_ablation_table_was_parsed_at_all(card):
    parsed = _card_ablation(card)
    assert len(parsed) == 6, f"parsed {len(parsed)} ablation rows, expected 6: {sorted(parsed)}"


def test_every_ablation_number_matches_the_results(card, results):
    scopes = {
        "all classes": {},
        "identity layouts only": {"identity": True},
        "other layouts": {"identity": False},
    }
    wrong = []
    for (card_name, scope), (present, masked, gap) in _card_ablation(card).items():
        model = CARD_NAME_TO_MODEL[card_name]
        filters = scopes[scope]
        actual_present = _accuracy(results, model, "present", **filters)
        actual_masked = _accuracy(results, model, "masked", **filters)
        for quoted, actual, what in (
            (present, actual_present, "present"),
            (masked, actual_masked, "masked"),
            (gap, actual_present - actual_masked, "gap"),
        ):
            if abs(quoted - actual) > TOLERANCE:
                wrong.append(f"{card_name}/{scope} {what}: card {quoted} vs {actual:.4f}")
    assert not wrong, "ablation table disagrees with the results:\n  " + "\n  ".join(wrong)


def test_the_non_identity_gap_is_zero_by_construction(card, results):
    """The card claims this is 0.000 for a stronger reason than robustness.

    If it ever stops being exactly zero, the masking has started touching
    layouts it should not, and the card's explanation becomes wrong.
    """
    for model in CARD_NAME_TO_MODEL.values():
        present = _accuracy(results, model, "present", identity=False)
        masked = _accuracy(results, model, "masked", identity=False)
        assert present == pytest.approx(masked, abs=1e-12), (
            f"{model}: masking changed a non-identity layout, so the marker band "
            "is no longer blank there and the model card's reasoning is stale"
        )
    assert "byte-identical image" in card


# ---------------------------------------------------------------- provenance


def test_the_card_names_the_dataset_its_numbers_belong_to(card):
    """A figure without its dataset is a figure about data that may not exist."""
    assert "2026-11-10" in card
    assert "reference_date" in card


def test_the_card_discloses_the_cnn_provenance_debt(card):
    """Until the CNN is refitted, the card must say so where the numbers are."""
    flat = " ".join(card.split())
    assert "no recorded configuration" in flat
    assert "0.8589" in flat and "overwritten" in flat and "0.7804" in flat
    assert "unreproduced outlier" in flat and "added after seeing the first three" in flat
    assert "seed 9" in flat and "validation only" in flat


def test_the_card_keeps_its_synthetic_templated_qualifier(card):
    """Required by docs/DESIGN_DECISIONS.md: never quotable as document-classification accuracy.

    Whitespace is collapsed first: the sentence is hard-wrapped in the source,
    so a naive substring search fails on the line break rather than on the
    claim, which would make this test misleading the day someone reflows the
    paragraph.
    """
    flat = " ".join(card.lower().split())
    assert "synthetic, templated layouts" in flat
    assert "no number here is evidence about real document classification" in flat


# ------------------------------------------------------------- ten-seed section

SEEDS = [str(i) for i in range(1, 11)]


def _ten_seed(results_path: Path = CLASSIFIER_LONG) -> pd.DataFrame:
    frame = pd.read_csv(results_path, dtype={"seed": str})
    return frame[(frame["model"] == "cnn_resnet18") & frame["seed"].isin(SEEDS)]


def test_the_ten_seed_table_matches_the_results(card):
    if not CLASSIFIER_LONG.is_file():
        pytest.skip("results/classifier_long.csv is absent")
    cnn = _ten_seed()
    assert sorted(cnn["seed"].unique(), key=int) == SEEDS, "results lack one of the ten seeds"
    section = _section(card, "## Ten-seed variance")
    rows = re.findall(
        r"^\|\s*(\d+)\s*\|\s*[\d.]+\s*\|\s*[\d.]+\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|",
        section,
        re.MULTILINE,
    )
    assert [r[0] for r in rows] == SEEDS
    accs = []
    for seed, accuracy, macro in rows:
        run = cnn[cnn["seed"] == seed]
        actual = _accuracy(run, "cnn_resnet18", "present")
        accs.append(actual)
        assert float(accuracy) == pytest.approx(actual, abs=TOLERANCE), seed
        assert float(macro) == pytest.approx(
            _macro_f1(run, "cnn_resnet18", "present"), abs=TOLERANCE
        )
    mean, sd = float(np.mean(accs)), float(np.std(accs, ddof=1))
    for quoted in (f"{mean:.4f}", f"sd {sd:.4f}", f"min {min(accs):.4f}", f"max {max(accs):.4f}"):
        assert quoted in card, f"the card does not state {quoted}"


def test_the_selection_rule_and_headline_are_stated(card):
    assert "validation** accuracy, ties" in card and "lower\nvalidation loss" in card
    assert "**cnn, mean of 10 seeds**" in card and "outlier" in card


def test_marker_gap_statements_match_the_results(card):
    if not CLASSIFIER_LONG.is_file():
        pytest.skip("results/classifier_long.csv is absent")
    cnn = _ten_seed()
    ident = cnn[cnn["true_type"].isin(IDENTITY_LAYOUTS)]
    acc = ident.groupby(["seed", "marker"])["correct"].mean().unstack()
    gap = acc["present"] - acc["masked"]
    section = _section(card, "### SPECIMEN marker ablation")
    assert f"{int((gap > 0).sum())} seeds positive" in section
    assert f"{int((gap < 0).sum())} negative" in section
    assert f"{gap.min():+.3f}" in section and f"{gap.max():+.3f}" in section
    for seed, value in gap.items():
        assert f"| {seed} | {value:+.4f} |" in section, seed
    assert "real but small" not in card and "no dependence" not in card.lower().replace(
        'neither "no dependence"', ""
    )


def test_the_per_condition_range_table_matches_the_results(card):
    if not CLASSIFIER_LONG.is_file():
        pytest.skip("results/classifier_long.csv is absent")
    cnn = _ten_seed()
    cnn = cnn[cnn["marker"] == "present"]
    by = cnn.groupby(["seed", "degradation", "level"])["correct"].mean().reset_index()
    stats = by.groupby(["degradation", "level"])["correct"].agg(["mean", "min", "max"])
    section = _section(card, "### Accuracy by condition across all ten seeds")
    for (degradation, level), row in stats.iterrows():
        expected = (
            f"| {degradation} {level} | {row['mean']:.3f} | {row['min']:.3f} | {row['max']:.3f} |"
        )
        assert expected in section, expected


def test_the_bootstrap_interval_matches_the_derived_results(card):
    path = PROJECT_ROOT / "results" / "classifier_variance_bootstrap.csv"
    if not path.is_file():
        pytest.skip("run `doculens classifier-variance`")
    b = pd.read_csv(path).iloc[0]
    for quoted in (f"{b['difference']:+.4f}", f"[{b['diff_ci_low']:.4f}, {b['diff_ci_high']:.4f}]"):
        assert quoted in card, quoted
    assert "synthetic, templated layouts only" in card

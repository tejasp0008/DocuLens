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
    # The README is the entry point; the detailed sections it summarises live in docs/.
    detail = [PROJECT_ROOT / "docs" / "WORKFLOW.md", PROJECT_ROOT / "docs" / "DIP_STUDY.md"]
    return "\n".join(p.read_text(encoding="utf-8") for p in [README, *detail] if p.is_file())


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


# ------------------------------------------- the OCR engine comparison table

OCR_LONG = PROJECT_ROOT / "results" / "ocr_long.csv"

OCR_TOLERANCE = 5e-5
"""The table quotes four decimals, so agreement is to the last digit."""


@pytest.fixture(scope="module")
def ocr_results() -> pd.DataFrame:
    """The engine comparison the README's second table reports."""
    if not OCR_LONG.is_file():
        pytest.skip("results/ocr_long.csv is absent; run `make eval-ocr`")
    return pd.read_csv(OCR_LONG)


@pytest.fixture(scope="module")
def ocr_table(readme: str) -> dict[str, tuple[float, float, float, float]]:
    """Parse 'What the comparison found' into {method: (cer, wer, field, conf)}."""
    start = readme.find("### What the comparison found")
    assert start >= 0, "the README no longer reports the engine comparison"
    section = readme[start : readme.find("\n### ", start + 1)]
    pattern = re.compile(
        r"^\|\s*`(?P<method>[a-z_0-9]+)`\s*\|[^|]*\|"
        r"\s*\*{0,2}(?P<cer>[\d.]+)\*{0,2}\s*\|\s*\*{0,2}(?P<wer>[\d.]+)\*{0,2}\s*\|"
        r"\s*\*{0,2}(?P<field>[\d.]+)\*{0,2}\s*\|\s*\*{0,2}(?P<conf>[\d.]+)\*{0,2}\s*\|$"
    )
    parsed = {}
    for line in section.splitlines():
        match = pattern.match(line.strip())
        if match:
            parsed[match["method"]] = tuple(
                float(match[key]) for key in ("cer", "wer", "field", "conf")
            )
    return parsed


def test_the_ocr_comparison_table_was_parsed_at_all(ocr_table, ocr_results):
    """The guard against the cell checks below passing on an empty parse."""
    assert len(ocr_table) == ocr_results["method"].nunique(), (
        f"parsed {sorted(ocr_table)} from the README but the results carry "
        f"{sorted(ocr_results['method'].unique())}"
    )


def test_every_ocr_comparison_cell_matches_the_results(ocr_table, ocr_results):
    """Cell by cell: this table is the project's answer on engine choice."""
    columns = ("cer", "wer", "field_accuracy", "mean_confidence")
    means = ocr_results.groupby("method")[list(columns)].mean()
    wrong = []
    for method, quoted in ocr_table.items():
        assert method in means.index, f"the README quotes unknown method {method!r}"
        for value, column in zip(quoted, columns, strict=True):
            actual = float(means.loc[method, column])
            # Confidence is quoted to one decimal, the rest to four.
            tolerance = 5e-2 if column == "mean_confidence" else OCR_TOLERANCE
            if abs(value - actual) > tolerance:
                wrong.append(f"{method} {column}: README {value} vs {actual:.6f}")
    assert not wrong, "README OCR table disagrees with ocr_long.csv:\n  " + "\n  ".join(wrong)


def test_the_quoted_call_count_and_scope_match_the_results(readme, ocr_results):
    """1152 calls, or the README is describing a different run."""
    flat = " ".join(readme.split())
    documents = ocr_results["doc_id"].nunique()
    conditions = ocr_results.groupby(["degradation", "level"]).ngroups
    methods = ocr_results["method"].nunique()
    assert len(ocr_results) == documents * conditions * methods
    assert (
        f"{methods} methods × {documents} test-split documents × "
        f"{conditions} capture conditions = {len(ocr_results)} OCR calls" in flat
    )


def test_the_quoted_preprocessing_penalty_for_paddleocr_is_real(readme, ocr_results):
    """The engine-swap claim, recomputed rather than trusted."""
    match = re.search(r"it \*costs\* ([\d.]+) CER points", readme)
    assert match, "the README no longer quantifies the PaddleOCR preprocessing penalty"
    means = ocr_results.groupby("method")["cer"].mean()
    actual = (means["paddleocr_pipeline_full"] - means["paddleocr_raw"]) * 100
    assert float(match[1]) == pytest.approx(actual, abs=0.05), (
        f"README claims {match[1]} CER points; the results give {actual:.2f}"
    )


def test_the_confidence_claim_that_blocks_the_escalation_rule_holds(readme, ocr_results):
    """The agent workflow depends on this, so the README's rho is recomputed here.

    If confidence ever does start tracking CER on the headline method, this
    test fails and the README's advice has to be revisited -- which is the
    point of pinning it rather than asserting it once in prose.
    """
    match = re.search(r"rho (?:−|-)0\.09", readme)
    assert match, "the README no longer states the headline method's confidence correlation"
    subset = ocr_results[ocr_results["method"] == "tesseract_pipeline_full"]
    cells = subset.groupby(["degradation", "level"])[["cer", "mean_confidence"]].mean()
    rho = cells["mean_confidence"].corr(cells["cer"], method="spearman")
    assert rho == pytest.approx(-0.09, abs=0.005), f"rho is now {rho:.4f}"
    assert abs(rho) < 0.5, "confidence now tracks CER; the escalation advice is stale"


# ------------------------------------------- the field extraction section

EXTRACTION_RULES = PROJECT_ROOT / "results" / "extraction_by_source__rules.csv"
EXTRACTION_LLM = PROJECT_ROOT / "results" / "extraction_by_source__llm_strict.csv"


def _f1(path: Path, source: str) -> float:
    """F1 for one OCR source from an extraction summary."""
    frame = pd.read_csv(path).set_index("ocr_source")
    return float(frame.loc[source, "f1"])


def test_the_quoted_extraction_f1_values_match_the_results(readme):
    """Both headline F1s, each against the file it came from."""
    for path, source, label in (
        (EXTRACTION_RULES, "tesseract_raw", "rules"),
        (EXTRACTION_LLM, "tesseract_raw", "llm"),
    ):
        if not path.is_file():
            pytest.skip(f"{path.name} is absent; run `doculens eval-extraction`")
        actual = _f1(path, source)
        assert f"{actual:.4f}" in readme, (
            f"the README no longer quotes the {label} F1 of {actual:.4f}"
        )


def test_the_readme_says_the_two_extraction_numbers_are_not_comparable(readme):
    """The scopes differ by 38x; presenting them as a contest would mislead."""
    flat = " ".join(readme.split())
    assert "not comparable" in flat
    assert "sample of 30" in flat


def test_the_quoted_paired_comparison_matches_the_results(readme):
    """The honest comparison: identical transcripts, both extractors."""
    paired = PROJECT_ROOT / "results" / "extraction_long__rules_paired30.csv"
    if not paired.is_file() or not EXTRACTION_LLM.is_file():
        pytest.skip("the paired extraction comparison has not been run")
    rules = pd.read_csv(paired)
    llm = pd.read_csv(PROJECT_ROOT / "results" / "extraction_long__llm_strict.csv")
    for frame, name in ((rules, "rules"), (llm, "llm")):
        correct = int(frame["exact"].sum())
        answered = int(frame["answered"].sum())
        precision = correct / answered if answered else 0.0
        recall = correct / len(frame) if len(frame) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        assert f"{f1:.4f}" in readme, f"the README no longer quotes the paired {name} F1 {f1:.4f}"


def test_the_quoted_field_decision_count_matches_the_long_results(readme):
    """28,544 decisions, or the scope the README describes has changed."""
    long_path = PROJECT_ROOT / "results" / "extraction_long__rules.csv"
    if not long_path.is_file():
        pytest.skip("results/extraction_long__rules.csv is absent")
    rows = len(pd.read_csv(long_path))
    flat = " ".join(readme.split())
    assert f"{rows:,} field decisions" in flat


def test_the_key_naming_claim_matches_the_measurement(readme):
    """The 24-of-47 invented keys and the F1 that goes with them."""
    unnamed = PROJECT_ROOT / "results" / "extraction_long__llm_unnamed.csv"
    if not unnamed.is_file():
        pytest.skip("the key-naming arm has not been run")
    from doculens.eval.extraction_eval import _rates
    from doculens.extraction.schemas import field_keys

    frame = pd.read_csv(unnamed)
    answered = frame[frame["answered"]]
    known = set(field_keys("invoice")) | set(field_keys("claim_form"))
    invented = len(set(answered["field_key"]) - known)
    distinct = answered["field_key"].nunique()
    f1 = float(_rates(frame)["f1"])
    flat = " ".join(readme.split())
    assert f"invents {invented} of {distinct} keys" in flat, (
        f"the README no longer states the measured {invented} of {distinct} invented keys"
    )
    assert f"{f1:.4f}" in readme, f"the README no longer quotes the unnamed-prompt F1 {f1:.4f}"


def test_the_quoted_held_out_f1_matches_the_val_results(readme):
    """The held-out number must come from the val run, not the test run."""
    path = PROJECT_ROOT / "results" / "extraction_by_source__rules_val.csv"
    if not path.is_file():
        pytest.skip("the held-out val extraction has not been run")
    actual = _f1(path, "tesseract_raw")
    assert f"{actual:.4f}" in readme, f"the README no longer quotes the held-out F1 of {actual:.4f}"


def test_the_readme_labels_the_test_number_as_development(readme):
    """A development number presented as held-out would overstate the result."""
    flat = " ".join(readme.split())
    assert "development number" in flat
    assert "held out" in flat
    assert "do not overfit" in flat


# ------------------------------------------------------- clause retrieval

RETRIEVAL_LONG = PROJECT_ROOT / "results" / "retrieval_long.csv"


def test_the_quoted_retrieval_numbers_match_the_test_split_results(readme):
    """Every cell of the README's retrieval table, against the scored run."""
    if not RETRIEVAL_LONG.is_file():
        pytest.skip("results/retrieval_long.csv is absent; run `doculens eval-retrieval`")
    from doculens.eval.retrieval_eval import summarise

    table = summarise(pd.read_csv(RETRIEVAL_LONG)).set_index("retriever")
    wrong = []
    for retriever in ("bm25", "dense", "hybrid"):
        for column in ("recall@1", "recall@5", "recall@10", "mrr"):
            actual = float(table.loc[retriever, column])
            if f"{actual:.4f}" not in readme:
                wrong.append(f"{retriever} {column} = {actual:.4f}")
    assert not wrong, "README retrieval table disagrees with the results:\n  " + "\n  ".join(wrong)


def test_the_readme_states_the_synthetic_caveat_on_retrieval(readme):
    """The strongest caveat on these numbers must travel with them."""
    flat = " ".join(readme.split())
    assert "written by the same author, so these numbers are optimistic" in flat
    assert "gap is not quantified" in flat


def test_the_readme_does_not_claim_more_than_the_intervals_support(readme):
    """This test previously demanded the opposite, and was wrong to.

    It used to require the README to state that BM25 wins at recall@1, which
    the per-retriever means do show. A paired bootstrap then put that lead at
    +0.0259 with a 95% interval of [-0.1207, +0.1724], so the claim was not
    established and both the README and this test were overstating it. The
    test now enforces the discipline instead of the conclusion.
    """
    flat = " ".join(readme.split())
    assert "not separable" in flat, "the README must say which gaps are not separable"
    assert "at least as good as either arm everywhere" in flat
    if not RETRIEVAL_LONG.is_file():
        pytest.skip("retrieval results absent")
    from doculens.eval.retrieval_eval import significance_table

    table = significance_table(pd.read_csv(RETRIEVAL_LONG), metrics=("recall@5", "rr"))
    separable = table[table["separable"]]
    # Only hybrid-over-dense should be separable. If anything else becomes
    # separable, the README's summary needs rewriting rather than this test
    # relaxing.
    assert set(zip(separable["left"], separable["right"], strict=True)) <= {("dense", "hybrid")}, (
        "a new separable difference appeared; the README summary is now understated"
    )


def test_the_readme_reports_the_support_gate_rates(readme):
    """A safety gate quoted without its error rates invites over-trust."""
    flat = " ".join(readme.split())
    assert "supported" in flat
    assert "19% of answerable questions" in flat
    assert "1 of 15 unanswerable" in flat


def test_the_readme_states_the_multilingual_ability_is_unmeasured(readme):
    """The model was chosen for a capability this project never tested."""
    flat = " ".join(readme.split())
    assert "multilingual ability is unmeasured" in flat
    assert "every one of the 146 queries is in English" in flat


def test_the_quoted_corpus_shape_matches_the_clause_corpus(readme):
    """52 clauses, one chunk each."""
    from doculens.rag.corpus import load_clauses

    clauses = load_clauses(PROJECT_ROOT / "data" / "corpus", PROJECT_ROOT)
    if not clauses:
        pytest.skip("no clause corpus on disk")
    flat = " ".join(readme.split())
    assert f"{len(clauses)} self-contained provisions" in flat
    assert f"all {len(clauses)} clauses have two queries each" in flat


# ------------------------------------------------------------- MCP server


def test_the_readme_lists_exactly_the_six_tools_the_server_exposes(readme):
    """The tool names in prose must be the ones actually served."""
    from doculens.services.base import PLANNED_TOOLS

    flat = " ".join(readme.split())
    for tool in PLANNED_TOOLS:
        assert f"`{tool.name}`" in flat, f"the README no longer names {tool.name}"


def test_the_readme_does_not_claim_a_client_was_tested(readme):
    """The only verified client is the SDK's own."""
    flat = " ".join(readme.split())
    assert "not against any client application" in flat


def test_the_readme_states_what_validate_claim_decides_from(readme):
    flat = " ".join(readme.split())
    assert "not from OCR output" in flat
    assert "never run on this data" in flat


def test_the_readme_agent_sample_matches_the_results_file(readme):
    """The one agent figure in the README, against the run that produced it."""
    path = PROJECT_ROOT / "results" / "agent_sample.csv"
    if not path.is_file():
        pytest.skip("results/agent_sample.csv is absent; run `make decide LIMIT=16`")
    frame = pd.read_csv(path)
    agree = int((frame["decision"] == frame["expected"]).sum())
    wrong_accepts = int(((frame["decision"] == "ACCEPT") & (frame["expected"] != "ACCEPT")).sum())
    flat = " ".join(readme.split())
    assert f"{agree} agree with the label" in flat
    assert f"{len(frame)}-bundle sample" in flat
    assert wrong_accepts == 0, "an unsafe ACCEPT appeared; the README's safety claim is now false"
    assert "none was wrongly ACCEPTed" in flat

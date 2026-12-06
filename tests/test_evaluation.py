"""the evaluation: metrics are right on crafted cases; the committed docs match the results."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd
import pytest

from doculens.eval.agent_eval import headline, per_class, recompute, wilson
from doculens.eval.agent_report import render
from doculens.eval.classifier_variance import select_seed

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
needs_results = pytest.mark.skipif(
    not (RESULTS / "agent_eval_headline.csv").is_file(), reason="results not generated"
)


def test_wilson_matches_known_values_and_handles_zero():
    lo, hi = wilson(0, 16)
    assert lo == 0.0 and hi == pytest.approx(0.1936, abs=1e-3)
    lo, hi = wilson(8, 10)
    assert (lo, hi) == pytest.approx((0.4902, 0.9433), abs=2e-3)
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_headline_counts_a_crafted_case():
    expected = ["ACCEPT", "ACCEPT", "REJECT", "ESCALATE", "ESCALATE"]
    predicted = ["ACCEPT", "ESCALATE", "ACCEPT", "ESCALATE", "ESCALATE"]
    h = headline(expected, predicted)
    assert h["false_accepts"] == 1 and h["n_system_accept"] == 2
    assert h["false_accept_share"] == 0.5 and h["false_accept_rate"] == pytest.approx(1 / 3)
    assert h["accept_recall"] == 0.5 and h["unnecessary_escalation"] == 0.5
    assert h["accuracy"] == 0.6


def test_always_escalate_has_no_accepts_so_no_false_accept_share():
    h = headline(["ACCEPT", "REJECT"], ["ESCALATE", "ESCALATE"])
    assert math.isnan(h["false_accept_share"]) and h["accept_recall"] == 0.0
    assert (
        per_class(["ACCEPT"], ["ESCALATE"]).set_index("class").loc["ESCALATE", "precision"] == 0.0
    )


def _row(rule: str, gates: list[tuple[str, bool]]) -> dict:
    return {
        "rule_decision": rule,
        "gates": json.dumps([{"name": n, "passed": ok, "detail": ""} for n, ok in gates]),
    }


def test_recompute_removes_gates_exactly_and_drops_the_rule_layer():
    frame = pd.DataFrame(
        [
            _row("ACCEPT", [("amount_crosscheck:d1", False)]),
            _row("REJECT", [("amount_crosscheck:d1", False)]),
            _row("ACCEPT", [("required_fields:d1", False), ("amount_crosscheck:d1", False)]),
        ]
    )
    assert recompute(frame).tolist() == ["ESCALATE", "ESCALATE", "ESCALATE"]
    assert recompute(frame, ("amount_crosscheck",)).tolist() == ["ACCEPT", "REJECT", "ESCALATE"]
    assert recompute(frame, (), use_rules=False).tolist() == ["ESCALATE"] * 3


def test_selection_reads_validation_only(tmp_path):
    for seed, (acc, loss) in {"1": (1.0, 0.6), "2": (1.0, 0.5), "3": (0.96, 0.1)}.items():
        (tmp_path / f"classifier_cnn_seed{seed}.json").write_text(
            json.dumps({"final_val_accuracy": acc, "final_val_loss": loss})
        )
    chosen, _ = select_seed(tmp_path, ("1", "2", "3"))
    assert chosen == "2"  # best accuracy, then lowest loss; seed 3's low loss does not win


@needs_results
def test_the_evaluation_document_is_the_rendering_of_the_results():
    committed = (ROOT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")
    assert committed == render(RESULTS), "regenerate docs/EVALUATION.md from the results"


@needs_results
def test_no_wrong_accept_claim_matches_the_decisions_file():
    decisions = pd.read_csv(RESULTS / "agent_eval_decisions.csv")
    wrong = int(((decisions["decision"] == "ACCEPT") & (decisions["expected"] != "ACCEPT")).sum())
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    assert wrong == 0, "a wrong ACCEPT appeared; the README's safety statement is now false"
    head = pd.read_csv(RESULTS / "agent_eval_headline.csv").iloc[0]
    interval = lambda k: f"{head[k]:.3f} [{head[k + '_lo']:.3f}, {head[k + '_hi']:.3f}]"  # noqa: E731
    for quoted in (interval("accept_recall"), interval("accuracy")):
        assert quoted in readme, quoted


@needs_results
def test_resume_bullets_use_only_numbers_in_the_evaluation_document():
    path = ROOT / "docs" / "RESUME_BULLETS.md"
    if not path.is_file():
        pytest.skip("docs/RESUME_BULLETS.md is a private, git-ignored file")
    bullets = path.read_text(encoding="utf-8")
    doc = (ROOT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for number in re.findall(r"\d+\.\d{3,4}", bullets):
        assert number in doc or number in readme, f"{number} is not in the evaluation document"


# ------------------------------------------------------ fault injection, doc types


def test_corruptions_change_the_amount_the_way_they_say():
    from doculens.agent import parse_amount
    from doculens.eval.fault_injection import CORRUPTIONS

    printed = "INR 3,84,875.21"
    base = parse_amount(printed)
    assert parse_amount(CORRUPTIONS["times_10"](printed)) == pytest.approx(base * 10, rel=1e-6)
    assert parse_amount(CORRUPTIONS["times_100"](printed)) == pytest.approx(base * 100, rel=1e-6)
    assert parse_amount(CORRUPTIONS["divided_by_10"](printed)) == pytest.approx(base / 10, rel=1e-6)
    assert parse_amount(CORRUPTIONS["divided_by_100"](printed)) == pytest.approx(
        base / 100, rel=1e-6
    )
    assert parse_amount(CORRUPTIONS["dropped_digit"](printed)) == pytest.approx(84875.21)
    assert parse_amount(CORRUPTIONS["decimal_point_lost"](printed)) == pytest.approx(38487521.0)


def test_corrupt_reads_edits_only_the_span_and_never_the_input():
    from doculens.eval.fault_injection import corrupt_reads

    reads = {
        "d1": {
            "raw": {"text": "Claim Amount: INR 100.00\nx"},
            "pipeline_full": {"text": "INR 100.00"},
        }
    }
    spans = [("d1", "claim_amount", "INR 100.00", 14, 24)]
    out = corrupt_reads(reads, spans, "times_10")
    assert out["d1"]["raw"]["text"] == "Claim Amount: INR 1,000.00\nx"
    assert out["d1"]["pipeline_full"]["text"] == "INR 100.00"
    both = corrupt_reads(reads, spans, "times_10", [("d1", "claim_amount", "INR 100.00", 0, 10)])
    assert both["d1"]["pipeline_full"]["text"] == "INR 1,000.00"
    assert reads["d1"]["raw"]["text"] == "Claim Amount: INR 100.00\nx"


def test_fault_injection_refuses_test_bundles(config):
    from doculens.eval.fault_injection import run

    manifest = pd.read_csv(config.paths.manifest_bundles)
    test_bundle = manifest[manifest["split"] == "test"]["bundle_id"].iloc[0]
    with pytest.raises(ValueError, match="test bundles"):
        run(config, [test_bundle])


def test_summarise_counts_wrong_accepts_in_both_scopes():
    from doculens.eval.fault_injection import summarise

    frame = pd.DataFrame(
        {
            "bundle_id": ["a", "a", "b"],
            "corruption": ["times_10"] * 3,
            "second_read": ["as_it_really_is"] * 3,
            "second_applied": [True] * 3,
            "clean_decision": ["REJECT", "REJECT", "ESCALATE"],
            "clean_gates_off": ["REJECT", "REJECT", "REJECT"],
            "gates_on": ["ESCALATE", "ESCALATE", "ESCALATE"],
            "gates_off": ["ACCEPT", "REJECT", "ACCEPT"],
        }
    )
    table = summarise(frame).set_index(["scope", "corruption"])
    assert table.loc[("attributable", "times_10"), "wrong_accepts_gates_off"] == 2
    assert table.loc[("attributable", "times_10"), "wrong_accepts_gates_on"] == 0
    assert table.loc[("attributable_and_gates_quiet", "times_10"), "n"] == 2


needs_data = pytest.mark.skipif(
    __import__("shutil").which("tesseract") is None
    or not (ROOT / "data/bundles/bundle_038").is_dir(),
    reason="needs tesseract and generated bundles",
)


@needs_data
def test_a_classifier_disagreement_escalates_and_agreement_changes_nothing(config):
    import dataclasses

    from doculens.agent import IntakeAgent

    cfg = dataclasses.replace(
        config,
        agent=dataclasses.replace(config.agent, document_types="classifier"),
        rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy"),
    )
    agent = IntakeAgent(cfg)
    real = agent.tools.call_tool
    agent.tools.call_tool = lambda name, args: (
        {"doc_type": "invoice"} if name == "classify_document" else real(name, args)
    )
    wrong = agent.decide("bundle_038")
    assert wrong.decision == "ESCALATE"
    assert any(n.startswith("document_type") for n in wrong.escalated_by)

    declared = {
        d.doc_id: d.kind.value
        for d in __import__("doculens.data.bundles", fromlist=["load_bundle"])
        .load_bundle(cfg.paths.bundles_dir / "bundle_038")
        .bundle.documents
    }
    order = iter(declared.values())
    agent.tools.call_tool = lambda name, args: (
        {"doc_type": next(order)} if name == "classify_document" else real(name, args)
    )
    right = agent.decide("bundle_038")
    assert right.decision == "REJECT" and not any(
        n.startswith("document_type") for n in right.escalated_by
    )

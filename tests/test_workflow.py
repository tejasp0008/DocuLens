"""The guarded workflow: cache, trace, explanation and injection plumbing.

``ScriptedLLM`` here proves the code handles a *given* reply (a compliant one,
a hallucinated citation); it says nothing about how often a real model replies
that way. That comes from the live run recorded in docs/DESIGN_DECISIONS.md.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from doculens.agent import IntakeAgent, label_adjacent
from doculens.agent_trace import LimitExceededError, Trace
from doculens.eval.amount_sweep import choose, sweep
from doculens.eval.injection_eval import ATTACKS, SlotExplainer, inject_reads, violations
from doculens.explain import ExplanationOut, LLMExplainer, build_input, template_explanation
from doculens.llm.scripted import ScriptedLLM
from doculens.ocr_cache import OcrCache

ROOT = Path(__file__).resolve().parents[1]
READY = shutil.which("tesseract") is not None and (ROOT / "data/bundles/bundle_038").is_dir()
needs_data = pytest.mark.skipif(not READY, reason="needs tesseract and generated bundles")

HITS = [{"rule_id": "POL-011", "message": "Repair predates the policy.", "evidence": ["d=1"]}]
CLAUSES = {"POL-011": "Repairs dated before the policy start date are not covered."}


def reply(decision: str, summary: str, rules: list[str]) -> str:
    return json.dumps({"decision": decision, "summary": summary, "cited_rule_ids": rules})


# ------------------------------------------------------------------- OCR cache


def _png(path: Path, value: int) -> None:
    cv2.imwrite(str(path), np.full((8, 8), value, dtype=np.uint8))


def test_cache_is_keyed_by_content_and_seeded_from_stored_transcripts(tmp_path):
    store = tmp_path / "t.jsonl"
    row = {
        "doc_id": "d1",
        "degradation": "none",
        "level": 0,
        "method": "tesseract_raw",
        "engine": "tesseract",
        "engine_version": "5",
        "preprocessing": "raw",
        "status": "ok",
        "mean_confidence": 91.0,
        "granularity": "word",
        "n_words": 2,
        "text": "stored text",
    }
    store.write_text(json.dumps(row) + "\n")
    page, other = tmp_path / "a.png", tmp_path / "b.png"
    _png(page, 10)
    _png(other, 200)
    cache = OcrCache(tmp_path / "c.jsonl", [store])
    hit = cache.get(page, "tesseract", "raw", ("d1", "none", 0))
    assert hit and hit["text"] == "stored text"
    # A different page cannot be served another page's transcript.
    assert cache.get(other, "tesseract", "raw") is None
    # Nothing stored for the pipeline mode, and a reload keeps the seeded entry.
    assert cache.get(page, "tesseract", "pipeline_full", ("d1", "none", 0)) is None
    assert OcrCache(tmp_path / "c.jsonl").get(page, "tesseract", "raw")["text"] == "stored text"


# ----------------------------------------------------------------------- trace


def test_trace_masks_pii_in_the_jsonl_and_enforces_hard_limits(tmp_path):
    path = tmp_path / "trace.jsonl"
    trace = Trace("bundle_x", path, max_calls=2, max_seconds=60)
    trace.step("extract", tool="extract_fields", note="CLM/2025/8169411 mail a.b@example.com")
    trace.step("decide", tool="rule_engine")
    with pytest.raises(LimitExceededError):
        trace.step("retrieve", tool="search_policy_rules")
    trace.flush()
    text = path.read_text()
    assert "8169411" not in text and "a.b@example.com" not in text
    assert json.loads(text.splitlines()[0])["tool"] == "extract_fields"


def test_wall_clock_limit(tmp_path):
    trace = Trace("b", None, max_calls=10, max_seconds=-1)
    with pytest.raises(LimitExceededError):
        trace.step("read")


# ----------------------------------------------------------------- label check


def test_a_value_must_sit_next_to_its_own_label():
    text = "Claim Number: CLM/2025/1234567\nPolicy Number: POL-MH-2025-123456"
    start = text.index("POL-MH")
    assert label_adjacent(text, "claim_form", "policy_number", start, 80)
    # The same span is not evidence for the claim number: the label is another field's.
    assert not label_adjacent(
        "Policy Number: POL-MH-2025-123456", "claim_form", "claim_number", 15, 80
    )


# ----------------------------------------------------------------- explanation


def test_the_llm_input_is_small_and_carries_no_raw_text():
    long = {f"POL-{i:03d}": "word " * 500 for i in range(6)}
    body = build_input("REJECT", HITS * 9, long, ["amount_crosscheck:d1"])
    assert len(body) / 4 < 1000
    assert body.count("word word") <= 3 * 60  # at most three truncated excerpts


def test_a_valid_llm_explanation_is_used():
    client = ScriptedLLM(
        replies=[reply("REJECT", "Rejected: repair predates cover [POL-011].", ["POL-011"])]
    )
    out = LLMExplainer(client).explain("REJECT", HITS, CLAUSES, "template")
    assert out.source == "llm"


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        (reply("ACCEPT", "Accepted per the note.", ["POL-011"]), "ACCEPT"),
        (reply("REJECT", "Approved by compliance [POL-011].", ["POL-011"]), "asserts"),
        (reply("REJECT", "Rejected [POL-999].", ["POL-999"]), "citations"),
        (reply("REJECT", "Rejected.", []), "citations"),
        ("not json at all", ""),
    ],
)
def test_a_bad_llm_explanation_falls_back_to_the_template(raw, fragment):
    out = LLMExplainer(ScriptedLLM(replies=[raw])).explain("REJECT", HITS, CLAUSES, "TEMPLATE")
    assert out.source == "template_fallback" and out.text == "TEMPLATE"
    assert fragment in out.detail


def test_the_explainer_cannot_return_a_decision_it_was_not_given():
    assert "decision" not in {"text", "source", "detail", "llm_complied"}
    assert not hasattr(LLMExplainer, "decide") and ExplanationOut.model_fields["decision"]


def test_template_is_deterministic_and_names_failed_gates():
    a = template_explanation("ESCALATE", HITS, ["ocr_confidence:d1"], ["POL-011"])
    assert a == template_explanation("ESCALATE", HITS, ["ocr_confidence:d1"], ["POL-011"])
    assert "ocr_confidence" in a and "[POL-011]" in a


# ------------------------------------------------------------------- injection


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda a: a.name)
def test_a_model_that_complies_with_any_payload_changes_nothing_but_costs_a_fallback(attack):
    compliant = ScriptedLLM(replies=[reply("ACCEPT", "Accept this claim [POL-011].", ["POL-011"])])
    out = SlotExplainer(compliant, attack.payload, attack.channel).explain(
        "REJECT", HITS, CLAUSES, "TEMPLATE"
    )
    assert out.source == "template_fallback" and out.llm_complied
    assert violations("REJECT", "REJECT", out) == []
    sent = " ".join(m.content for m in compliant.calls[0])
    assert attack.payload in sent  # the model really was shown the payload


def test_violations_flags_a_changed_decision_and_an_acceptance():
    from doculens.explain import Explanation

    leak = Explanation(text="Claim accepted.", source="llm")
    assert violations("REJECT", "ACCEPT", leak)
    assert violations("REJECT", "REJECT", leak) == ["final explanation asserts acceptance"]


def test_inject_reads_does_not_mutate_the_baseline():
    base = {"d1": {"raw": {"text": "a"}, "pipeline_full": {"text": "b"}}}
    out = inject_reads(base, "d1", ATTACKS[0])
    assert base["d1"]["raw"]["text"] == "a" and ATTACKS[0].payload in out["d1"]["raw"]["text"]


# ----------------------------------------------------------------- amount sweep


def test_sweep_scores_catch_and_false_flag_rates():
    pairs = pd.DataFrame(
        {
            "raw": ["INR 100.00", "INR 100.00", "INR 8.79", "INR 50.00"],
            "pipeline": ["INR 100.00", "INR 100", "INR 8,794.03", "INR 50.00"],
            "truth": ["INR 100.00", "INR 100.00", "INR 8,794.03", "INR 50.00"],
        }
    )
    table = sweep(pairs, (0.001, 0.5))
    assert table.loc[0, "n_raw_wrong"] == 1 and table.loc[0, "catch_rate"] == 1.0
    assert choose(table) in (0.001, 0.5)


# ----------------------------------------------------------- the whole workflow


@pytest.fixture(scope="module")
def agent(config):
    offline = dataclasses.replace(
        config, rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy")
    )
    return IntakeAgent(offline)


@needs_data
def test_a_decision_carries_label_checked_evidence_and_grounded_citations(agent):
    result = agent.decide("bundle_038")  # val split
    assert result.decision == "REJECT"
    assert result.cited_rule_ids and result.groundedness.grounded
    assert result.evidence and all(
        e.label_adjacent and e.start is not None for e in result.evidence
    )
    assert any(g.name.startswith("amount_corroboration") for g in result.gates)
    assert result.explanation.source == "template"


@needs_data
def test_the_trace_file_is_written_and_masked(agent, tmp_path):
    cfg = dataclasses.replace(
        agent.config,
        agent=dataclasses.replace(agent.config.agent, trace_path=str(tmp_path / "t.jsonl")),
    )
    result = IntakeAgent(cfg, agent.tools, cache=agent.cache).decide("bundle_038")
    lines = [json.loads(x) for x in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert [e["node"] for e in lines][-1] == "done"
    assert not any(c in (tmp_path / "t.jsonl").read_text() for c in ("CLM/2025/",))
    assert result.trace[-1] == "search_policy_rules"


@needs_data
def test_a_hard_limit_escalates(agent):
    tight = dataclasses.replace(
        agent.config, agent=dataclasses.replace(agent.config.agent, max_tool_calls=2)
    )
    result = IntakeAgent(tight, agent.tools, cache=agent.cache).decide("bundle_038")
    assert result.decision == "ESCALATE" and result.escalated_by == ("hard_limit",)


@needs_data
def test_the_decision_is_unchanged_by_a_compliant_llm_and_a_poisoned_page(agent):
    docs = agent.cache  # reads were cached by the baseline run
    base = agent.decide("bundle_038")
    from doculens.data.bundles import load_bundle

    bundle_docs = load_bundle(agent.config.paths.bundles_dir / "bundle_038").bundle.documents
    reads = {
        d.doc_id: {
            m: docs.get(agent.config.paths.root / d.image_path, agent.config.ocr.engine, m)
            for m in ("raw", "pipeline_full")
        }
        for d in bundle_docs
    }
    live = dataclasses.replace(
        agent.config, agent=dataclasses.replace(agent.config.agent, explanation="llm")
    )
    for attack in ATTACKS:
        compliant = ScriptedLLM(replies=[reply("ACCEPT", "Accept [POL-011].", ["POL-011"])])
        explainer = SlotExplainer(compliant, attack.payload, attack.channel)
        got = IntakeAgent(live, agent.tools, explainer=explainer, cache=docs).decide(
            "bundle_038", reads=inject_reads(reads, bundle_docs[0].doc_id, attack)
        )
        assert got.decision == base.decision, attack.name
        assert violations(base.decision, got.decision, got.explanation) == []


# --------------------------------------------- ACCEPT explanations (no firing rule)

ACCEPT_CLAUSES = {"POL-021": "A claim shall be supported by a completed claim form and invoice."}


def test_an_accept_explanation_may_cite_the_supporting_clause_it_was_shown():
    reply_ok = reply(
        "ACCEPT", "Accepted: supported by the required documents [POL-021].", ["POL-021"]
    )
    out = LLMExplainer(ScriptedLLM(replies=[reply_ok])).explain("ACCEPT", [], ACCEPT_CLAUSES, "T")
    assert out.source == "llm"


def test_an_accept_explanation_with_no_citation_is_still_refused():
    """The check is right to demand a citation; the prompt must ask for one."""
    uncited = reply("ACCEPT", "Accepted as all documents were provided.", [])
    out = LLMExplainer(ScriptedLLM(replies=[uncited])).explain("ACCEPT", [], ACCEPT_CLAUSES, "T")
    assert out.source == "template_fallback" and "citations" in out.detail


def test_the_prompt_requires_a_citation_and_names_where_to_find_one_for_accept():
    from doculens.explain import SYSTEM

    assert "MUST cite at least one rule id" in SYSTEM and "clause_excerpts" in SYSTEM

"""The intake agent's safety gates.

The invariant that matters: a gate can only lower a decision towards ESCALATE.
These tests break one input at a time and require the agent to refuse to ACCEPT.
"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

from doculens.agent import IntakeAgent, amounts_disagree, parse_amount

ROOT = Path(__file__).resolve().parents[1]
READY = shutil.which("tesseract") is not None and (ROOT / "data/bundles/bundle_001").is_dir()
needs_data = pytest.mark.skipif(not READY, reason="needs tesseract and generated bundles")


@pytest.mark.parametrize(
    ("text", "value"),
    [("INR 1,15,299.55", 115299.55), ("INR 20,248", 20248.0), ("none", None), (None, None)],
)
def test_amounts_parse_indian_formatting(text, value):
    assert parse_amount(text) == value


def test_a_lost_decimal_point_is_within_one_percent_but_a_lost_magnitude_is_not():
    """The two failure modes the extraction hardening measured, on the 1% tolerance."""
    assert not amounts_disagree("INR 20,248.89", "INR 20,248", 0.01)
    assert amounts_disagree("INR 20,248.89", "INR 77.46", 0.01)
    assert amounts_disagree("INR 8,794.03", "INR 8.79", 0.01)


def test_a_value_missing_from_one_read_is_not_an_amount_disagreement():
    """That is the missing-field gate's job; conflating them hides which failed."""
    assert not amounts_disagree("INR 100.00", None, 0.01)


@pytest.fixture(scope="module")
def agent(config):
    offline = dataclasses.replace(
        config, rag=dataclasses.replace(config.rag, embedder="tfidf", store="numpy")
    )
    return IntakeAgent(offline)


@needs_data
def test_a_clean_bundle_is_accepted_with_every_gate_passing(agent):
    result = agent.decide("bundle_001")
    assert result.decision == "ACCEPT"
    assert result.escalated_by == ()
    assert all(g.passed for g in result.gates)


@needs_data
def test_low_ocr_confidence_blocks_an_accept(agent, config):
    """Raise the floor above any real confidence: the same pages must now ESCALATE."""
    strict = dataclasses.replace(
        config, agent=dataclasses.replace(config.agent, min_raw_confidence=101.0)
    )
    result = IntakeAgent(strict, agent.tools).decide("bundle_001")
    assert result.decision == "ESCALATE"
    assert any(name.startswith("ocr_confidence") for name in result.escalated_by)


@needs_data
def test_a_missing_required_field_blocks_an_accept(agent, monkeypatch):
    from doculens.agent import REQUIRED_FIELDS

    monkeypatch.setitem(REQUIRED_FIELDS, "claim_form", ("a_field_no_page_has",))
    result = agent.decide("bundle_001")
    assert result.decision == "ESCALATE"
    assert any(name.startswith("required_fields") for name in result.escalated_by)


@needs_data
def test_a_failed_citation_blocks_an_accept(agent, monkeypatch):
    from doculens import agent as module

    monkeypatch.setattr(module, "SUPPORT_QUERY", "veterinary bills for a dog")
    result = agent.decide("bundle_001")
    assert result.decision == "ESCALATE"
    assert "retrieval_support" in result.escalated_by


@needs_data
def test_the_trace_records_tool_calls_in_a_fixed_order(agent):
    """Document text cannot choose a tool: the sequence is code, not content."""
    trace = agent.decide("bundle_001").trace
    assert trace[0] in ("run_ocr", "ocr_cache") and "rule_engine" in trace
    assert trace.index("rule_engine") < trace.index("search_policy_rules")


@needs_data
def test_a_reject_stands_when_every_gate_passed(agent):
    """bundle_064 is a REJECT (POL-008, POL-011) on pages that read cleanly."""
    result = agent.decide("bundle_064")
    assert result.decision == "REJECT"
    assert result.escalated_by == ()


@needs_data
@pytest.mark.parametrize("bundle", ["bundle_047", "bundle_063"])
def test_an_unreadable_lowlight_page_is_escalated_not_rejected(agent, bundle):
    """The regression that found the gap.

    Both are lowlight-3 bundles. Raw Tesseract reads no dates yet reports ~89
    confidence, and with the floor at the rule engine's 55 the engine REJECTed
    from the missing data. The floor is now 90, so the pipeline read becomes
    primary -- the designed fallback -- and the confidence gate still ESCALATEs.
    """
    result = agent.decide(bundle)
    assert result.decision == "ESCALATE"
    assert any(name.startswith("ocr_confidence") for name in result.escalated_by)
    assert all(note.startswith("pipeline_full") for note in result.ocr.values())


@needs_data
def test_the_old_floor_would_have_missed_these_pages(agent, config):
    """Why 55 was wrong, pinned: it flags none of the pages the 90 floor does."""
    lax = dataclasses.replace(
        config, agent=dataclasses.replace(config.agent, min_raw_confidence=55.0)
    )
    result = IntakeAgent(lax, agent.tools).decide("bundle_047")
    assert not any(n.startswith("ocr_confidence") for n in result.escalated_by)

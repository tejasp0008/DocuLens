"""A deterministic intake agent: images in, a cited decision out.

No LLM. Every step is a tool already tested elsewhere, and the order is fixed
in code, so document text can never choose a tool or change a rule -- the
guarantee is architectural, not a prompt.

The pipeline, per document: read the raw image (Session 4b: raw Tesseract is
the better primary read), fall back to the preprocessed read when raw
confidence is low, extract fields, then cross-check every amount between the
two reads. The rule engine decides from the *extracted* fields and the
*measured* confidence, which is the half of the Session 1b gap that
``validate_claim`` over stored bundles never exercised.

Safety, from CLAUDE.md: the agent never ACCEPTs when a required field is
missing, OCR confidence is low, retrieval finds no supporting rule, or the
decision cannot cite a retrieved rule. Each of those is a named gate that
turns the result into ESCALATE. **A failed gate overrides REJECT as well as ACCEPT**:
the evidence behind the verdict is unreliable either way. A gate can only move a
decision towards ESCALATE; none can raise one. A REJECT stands only when every
gate passed.
"""

from __future__ import annotations

import logging
import re
from datetime import date

from pydantic import BaseModel, ConfigDict

from doculens.config import Config
from doculens.data.bundles import load_bundle
from doculens.rag.groundedness import Citation, GroundednessReport, check_citations
from doculens.rules.models import ClaimBundle, Decision, DocumentKind, DocumentRecord
from doculens.services.tools import DocuLensTools

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = {
    "claim_form": ("policy_number", "claim_number", "claim_amount"),
    "invoice": ("policy_number", "claim_number", "total_amount"),
}
"""Fields without which a decision cannot responsibly be made."""

AMOUNT_FIELDS = {
    "claim_form": ("estimated_loss", "claim_amount"),
    "invoice": ("labour_charges", "parts_cost", "subtotal", "cgst", "sgst", "total_amount"),
}
SUPPORT_QUERY = "documents required to support a claim"
"""Citation for an ACCEPT: the clause that says what a claim needs."""


class Gate(BaseModel):
    """One safety check and whether it held."""

    model_config = ConfigDict(frozen=True)

    name: str
    passed: bool
    detail: str


class AgentDecision(BaseModel):
    """The agent's cited decision for one bundle.

    Attributes:
        bundle_id: Bundle decided.
        decision: ``ACCEPT``, ``ESCALATE`` or ``REJECT``.
        rule_ids: Rules that determined the rule engine's verdict.
        gates: Every safety gate, passed or failed.
        escalated_by: Names of the failed gates, empty when none failed.
        citations: Clause ids the decision cites.
        groundedness: Whether every citation is in the retrieved set.
        ocr: ``doc_id -> which read was primary and its confidence``.
        trace: The ordered tool calls made.
    """

    model_config = ConfigDict(frozen=True)

    bundle_id: str
    decision: str
    rule_ids: tuple[str, ...]
    gates: tuple[Gate, ...]
    escalated_by: tuple[str, ...]
    citations: tuple[str, ...]
    groundedness: GroundednessReport
    ocr: dict[str, str]
    trace: tuple[str, ...]


def parse_amount(value: str | None) -> float | None:
    """Parse an Indian-formatted amount such as ``INR 1,15,299.55``.

    Args:
        value: The extracted text.

    Returns:
        The number, or ``None`` if there is none to read.
    """
    match = re.search(r"\d[\d,]*(?:\.\d+)?", value or "")
    if not match:
        return None
    try:
        return float(match.group(0).replace(",", ""))
    except ValueError:
        return None


def amounts_disagree(first: str | None, second: str | None, tolerance: float) -> bool:
    """Report whether two reads of one amount differ beyond ``tolerance``.

    Args:
        first: Amount from the raw read.
        second: Amount from the pipeline read.
        tolerance: Relative tolerance.

    Returns:
        True if both parse and differ by more than ``tolerance``. A value
        missing from one read is *not* a disagreement here -- it is caught by
        the missing-field gate, and conflating the two would hide which.
    """
    a, b = parse_amount(first), parse_amount(second)
    if a is None or b is None:
        return False
    return abs(a - b) > tolerance * max(abs(a), abs(b), 1e-9)


class IntakeAgent:
    """Reads a stored bundle's images and decides it, with every gate recorded."""

    def __init__(self, config: Config, tools: DocuLensTools | None = None) -> None:
        """Initialise the agent.

        Args:
            config: Validated configuration.
            tools: A tool service to reuse, so models load once across bundles.
        """
        self.config = config
        self.tools = tools or DocuLensTools(config)

    def _call(self, trace: list[str], name: str, arguments: dict) -> dict:
        """Call one tool and record it."""
        trace.append(name)
        return self.tools.call_tool(name, arguments)

    def decide(self, bundle_id: str, seen_claim_numbers: tuple[str, ...] = ()) -> AgentDecision:
        """Decide one stored bundle from its page images.

        Args:
            bundle_id: Bundle identifier, e.g. ``bundle_001``.
            seen_claim_numbers: Claim numbers already submitted.

        Returns:
            The decision with every gate and citation.
        """
        loaded = load_bundle(self.config.paths.bundles_dir / bundle_id)
        stored = loaded.bundle
        floor = self.config.agent.min_raw_confidence
        trace: list[str] = []
        gates: list[Gate] = []
        records: list[DocumentRecord] = []
        ocr_note: dict[str, str] = {}

        for doc in stored.documents:
            image = {"path": doc.image_path}
            raw = self._call(trace, "run_ocr", {"image": image})
            piped = self._call(trace, "run_ocr", {"image": image, "pipeline": "pipeline_full"})
            if "kind" in raw or "kind" in piped:
                gates.append(Gate(name=f"ocr:{doc.doc_id}", passed=False, detail=str(raw)[:120]))
                continue
            confident = raw["mean_confidence"] >= floor
            primary, label = (raw, "raw") if confident else (piped, "pipeline_full")
            ocr_note[doc.doc_id] = f"{label} (raw confidence {raw['mean_confidence']:.1f})"
            kind = doc.kind.value if hasattr(doc.kind, "value") else str(doc.kind)

            extracted = self._call(
                trace,
                "extract_fields",
                {
                    "doc_type": kind,
                    "text": primary["text"],
                    "doc_id": doc.doc_id,
                    "ocr_source": f"tesseract_{label}",
                },
            )
            other = self._call(
                trace,
                "extract_fields",
                {
                    "doc_type": kind,
                    "text": (piped if confident else raw)["text"],
                    "doc_id": doc.doc_id,
                },
            )
            fields = {f["key"]: f["value"] for f in extracted.get("fields", ())}
            second = {f["key"]: f["value"] for f in other.get("fields", ())}

            missing = [k for k in REQUIRED_FIELDS.get(kind, ()) if not fields.get(k)]
            gates.append(
                Gate(
                    name=f"required_fields:{doc.doc_id}",
                    passed=not missing,
                    detail=f"missing {missing}" if missing else "all present",
                )
            )
            bad = [
                k
                for k in AMOUNT_FIELDS.get(kind, ())
                if amounts_disagree(
                    fields.get(k), second.get(k), self.config.agent.amount_tolerance
                )
            ]
            gates.append(
                Gate(
                    name=f"amount_crosscheck:{doc.doc_id}",
                    passed=not bad,
                    detail=f"raw and pipeline reads disagree on {bad}"
                    if bad
                    else "reads agree within tolerance",
                )
            )
            gates.append(
                Gate(
                    name=f"ocr_confidence:{doc.doc_id}",
                    passed=confident,
                    detail=f"raw confidence {raw['mean_confidence']:.1f} vs floor {floor}",
                )
            )
            records.append(
                DocumentRecord(
                    doc_id=doc.doc_id,
                    kind=DocumentKind(kind),
                    fields={k: v for k, v in fields.items() if v},
                    text=primary["text"],
                    readable=confident,
                    ocr_confidence=float(raw["mean_confidence"]),
                    degradation=doc.degradation,
                    level=doc.level,
                    image_path=doc.image_path,
                )
            )

        claim = ClaimBundle(
            bundle_id=stored.bundle_id,
            claim_number=stored.claim_number,
            policy=stored.policy,
            documents=tuple(records),
            submitted_on=stored.submitted_on
            if isinstance(stored.submitted_on, date)
            else date.today(),
            split=stored.split,
        )
        verdict = self.tools._rules().evaluate(claim, seen_claim_numbers)
        trace.append("rule_engine")
        decision = Decision(verdict.decision)
        rule_ids = tuple(verdict.rule_ids)

        # Retrieval: a decision must cite clauses the retriever actually returned.
        cited = rule_ids or ("POL-021",)
        queries = [h.message for h in verdict.hits if h.rule_id in cited] or [SUPPORT_QUERY]
        retrieved: set[str] = set()
        supported = True
        for query in queries:
            found = self._call(trace, "search_policy_rules", {"query": query, "top_k": 5})
            retrieved |= {c["clause_id"] for c in found.get("clauses", ())}
            supported &= bool(found.get("supported"))
        corpus = {cid: c.text for cid, c in self.tools._retrieval_index().chunks.items()}
        report = check_citations([Citation(clause_id=c) for c in cited], sorted(retrieved), corpus)
        gates.append(
            Gate(
                name="retrieval_support",
                passed=supported,
                detail="every query found supporting clauses"
                if supported
                else "no supporting clause found for a cited rule",
            )
        )
        gates.append(
            Gate(
                name="citations_grounded",
                passed=report.grounded,
                detail=f"score {report.score:.2f}, {len(report.violations)} violation(s)",
            )
        )

        failed = tuple(g.name for g in gates if not g.passed)
        # A failed gate means the evidence behind the verdict is unreliable, so
        # the verdict must not stand -- in *either* direction. Found on bundles
        # 047 and 063: a lowlight-3 page read as empty, no gate was needed to
        # stop an ACCEPT, but the rule engine REJECTed a claim from missing data.
        # Wrongly denying a claim on a failed read is worse than escalating it.
        if failed and decision is not Decision.ESCALATE:
            decision = Decision.ESCALATE
        return AgentDecision(
            bundle_id=stored.bundle_id,
            decision=decision.value,
            rule_ids=rule_ids,
            gates=tuple(gates),
            escalated_by=failed if decision is Decision.ESCALATE else (),
            citations=tuple(cited),
            groundedness=report,
            ocr=ocr_note,
            trace=tuple(trace),
        )

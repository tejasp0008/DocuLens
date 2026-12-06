"""A guarded agent workflow: images in, a cited decision out.

**Tool routing is fixed in code, with conditional fallbacks. No LLM chooses a
tool or a decision** -- deliberately: document text cannot steer tool use when
nothing that reads it picks the tools. The only optional LLM use is writing an
explanation of a decision that is already final (:mod:`doculens.explain`).

Nodes, in order: ``read`` (cached OCR, raw first, pipeline fallback) ->
``extract`` -> ``cross_check`` -> ``decide`` (rule engine, the source of
truth) -> ``retrieve`` -> ``ground`` -> ``explain``. Hard limits on tool calls
and wall-clock time ESCALATE when crossed.

The pipeline, per document: read the raw image (the extraction hardening: raw Tesseract is
the better primary read), fall back to the preprocessed read when raw
confidence is low, extract fields, then cross-check every amount between the
two reads. The rule engine decides from the *extracted* fields and the
*measured* confidence, which is the half of the data hardening gap that
``validate_claim`` over stored bundles never exercised.

Safety rules: the agent never ACCEPTs when a required field is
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

from doculens.agent_trace import LimitExceededError, Trace
from doculens.config import Config
from doculens.data.bundles import load_bundle
from doculens.eval.ocr_compare import transcript_path
from doculens.explain import Explanation, LLMExplainer, template_explanation
from doculens.extraction.rules import RULES, label_token
from doculens.ocr_cache import OcrCache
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
DECISIVE_AMOUNT = {"claim_form": "claim_amount", "invoice": "total_amount"}
"""The amount a decision can turn on; it needs two agreeing reads, never one."""
SUPPORT_QUERY = "documents required to support a claim"
"""Citation for an ACCEPT: the clause that says what a claim needs."""
NODES = ("read", "extract", "cross_check", "decide", "retrieve", "ground", "explain")


class Gate(BaseModel):
    """One safety check and whether it held."""

    model_config = ConfigDict(frozen=True)

    name: str
    passed: bool
    detail: str


class EvidenceSpan(BaseModel):
    """A value the decision relied on, and where it sits in the page text.

    Attributes:
        doc_id: Document the value was read from.
        field: Schema field key.
        value: The value as extracted.
        start: Span start in the primary transcript, ``None`` if not located.
        end: Span end.
        label_adjacent: Whether the field's printed label sits just before the
            span. Containment is not enough: 1,317 wrong answers in the extraction hardening
            were another field's value that was genuinely on the page.
    """

    model_config = ConfigDict(frozen=True)

    doc_id: str
    field: str
    value: str
    start: int | None = None
    end: int | None = None
    label_adjacent: bool = False


class AgentDecision(BaseModel):
    """The agent's cited decision for one bundle.

    Attributes:
        bundle_id: Bundle decided.
        decision: ``ACCEPT``, ``ESCALATE`` or ``REJECT``.
        rule_ids: Rules that determined the rule engine's verdict.
        rule_decision: The rule engine's verdict *before* any safety gate, so a
            gate ablation can be computed exactly from a stored decision.
        retrieved: Clause ids the retriever returned for this decision's queries.
        cited_rule_ids: Clause ids the decision cites, all of which must be in
            the retrieved set.
        evidence: Located, label-checked spans the decision relied on.
        gates: Every safety gate, passed or failed.
        escalated_by: Names of the failed gates, empty when none failed.
        groundedness: Whether every citation is in the retrieved set.
        explanation: Text explaining the decision, with its source.
        ocr: ``doc_id -> which read was primary and its confidence``.
        trace: Ordered tool calls (``ocr_cache`` marks a cached read).
        hits: Rules that fired, as ``{rule_id, message}`` (for the demo).
        events: The masked trace events of this run.
    """

    model_config = ConfigDict(frozen=True)

    bundle_id: str
    decision: str
    rule_ids: tuple[str, ...]
    rule_decision: str
    retrieved: tuple[str, ...]
    cited_rule_ids: tuple[str, ...]
    evidence: tuple[EvidenceSpan, ...]
    gates: tuple[Gate, ...]
    escalated_by: tuple[str, ...]
    groundedness: GroundednessReport
    explanation: Explanation
    ocr: dict[str, str]
    trace: tuple[str, ...]
    hits: tuple[dict[str, str], ...] = ()
    events: tuple[dict, ...] = ()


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
        the corroboration gate, and conflating the two would hide which.
    """
    a, b = parse_amount(first), parse_amount(second)
    if a is None or b is None:
        return False
    return abs(a - b) > tolerance * max(abs(a), abs(b), 1e-9)


def label_adjacent(text: str, kind: str, key: str, start: int, window: int) -> bool:
    """Check that a field's printed label sits just before a span.

    Args:
        text: The transcript the span indexes into.
        kind: Document type.
        key: Field key.
        start: Span start.
        window: Characters before the span to search.

    Returns:
        True if any printed label alias of ``key`` appears in the window.
    """
    before = label_token(text[max(0, start - window) : start])
    return any(
        label_token(alias) in before
        for rule in RULES.get(kind, ())
        if rule.key == key
        for alias in rule.labels
    )


class IntakeAgent:
    """Reads a stored bundle's images and decides it, with every gate recorded."""

    def __init__(
        self,
        config: Config,
        tools: DocuLensTools | None = None,
        explainer: LLMExplainer | None = None,
        cache: OcrCache | None = None,
    ) -> None:
        """Initialise the agent.

        Args:
            config: Validated configuration.
            tools: A tool service to reuse, so models load once across bundles.
            explainer: An LLM explainer; built from ``llm`` config when
                ``agent.explanation`` is ``llm`` and none is given.
            cache: An OCR cache; one is built from config when omitted.
        """
        self.config = config
        self.tools = tools or DocuLensTools(config)
        if explainer is None and config.agent.explanation == "llm":
            from doculens.llm.registry import build_client

            explainer = LLMExplainer(build_client(config))
        self.explainer = explainer
        root = config.paths.root
        self.cache = cache or OcrCache(
            root / config.agent.ocr_cache_path,
            [
                transcript_path(config, "bundles_test"),
                transcript_path(config, "val_tesseract"),
            ],
        )

    def _call(self, trace: Trace, node: str, name: str, arguments: dict) -> dict:
        """Call one tool, counted against the hard limits and traced."""
        trace.step(node, tool=name, doc=arguments.get("doc_id") or "")
        return self.tools.call_tool(name, arguments)

    def _read(self, trace: Trace, doc, mode: str, override: dict | None) -> dict:
        """Read one page in one mode: override, then cache, then the engine."""
        if override and mode in override:
            trace.step("read", doc=doc.doc_id, mode=mode, source="override")
            return override[mode]
        engine = self.config.ocr.engine
        path = self.config.paths.root / (doc.image_path or "")
        identity = (doc.doc_id, doc.degradation, int(doc.level))
        hit = self.cache.get(path, engine, mode, identity)
        if hit is not None:
            trace.tools.append("ocr_cache")
            trace.step("read", doc=doc.doc_id, mode=mode, source="cache")
            return hit
        args = {"image": {"path": doc.image_path}}
        if mode != "raw":
            args["pipeline"] = mode
        result = self._call(trace, "read", "run_ocr", args)
        if "kind" not in result:
            self.cache.put(path, engine, mode, result)
        return result

    def decide(
        self,
        bundle_id: str,
        seen_claim_numbers: tuple[str, ...] = (),
        reads: dict[str, dict] | None = None,
        clause_override: dict[str, str] | None = None,
    ) -> AgentDecision:
        """Decide one stored bundle from its page images.

        Args:
            bundle_id: Bundle identifier, e.g. ``bundle_001``.
            seen_claim_numbers: Claim numbers already submitted.
            reads: Optional ``doc_id -> {mode: run_ocr output}`` replacing the
                OCR step, for the injection suite.
            clause_override: Optional ``clause_id -> text`` replacing clause
                text *shown to the explainer only*, for the injection suite.

        Returns:
            The decision with every gate, citation and span.
        """
        cfg = self.config.agent
        trace = Trace(
            bundle_id,
            self.config.paths.root / cfg.trace_path,
            cfg.max_tool_calls,
            cfg.max_seconds,
        )
        try:
            result = self._run(trace, bundle_id, seen_claim_numbers, reads, clause_override)
        except LimitExceededError as exc:
            logger.warning("hard limit for %s: %s", bundle_id, exc)
            gate = Gate(name="hard_limit", passed=False, detail=str(exc))
            result = AgentDecision(
                bundle_id=bundle_id,
                decision=Decision.ESCALATE.value,
                rule_ids=(),
                rule_decision="",
                retrieved=(),
                cited_rule_ids=(),
                evidence=(),
                gates=(gate,),
                escalated_by=("hard_limit",),
                groundedness=GroundednessReport(
                    n_citations=0, n_grounded=0, violations=(), score=0.0
                ),
                explanation=Explanation(
                    text=f"Escalated: {exc}.", source="template", detail="hard limit"
                ),
                ocr={},
                trace=tuple(trace.tools),
                events=tuple(trace.events),
            )
        trace.flush()
        return result

    def _run(self, trace, bundle_id, seen_claim_numbers, reads, clause_override) -> AgentDecision:
        """Run the nodes in their fixed order."""
        loaded = load_bundle(self.config.paths.bundles_dir / bundle_id)
        stored = loaded.bundle
        floor = self.config.agent.min_raw_confidence
        tol = self.config.agent.amount_tolerance
        window = self.config.agent.label_window_chars
        gates: list[Gate] = []
        records: list[DocumentRecord] = []
        ocr_note: dict[str, str] = {}
        spans: dict[tuple[str, str], tuple[str, str, int | None, int | None, bool]] = {}

        for doc in stored.documents:
            override = (reads or {}).get(doc.doc_id)
            raw = self._read(trace, doc, "raw", override)
            piped = self._read(trace, doc, "pipeline_full", override)
            if "kind" in raw or "kind" in piped:
                gates.append(Gate(name=f"ocr:{doc.doc_id}", passed=False, detail=str(raw)[:120]))
                continue
            confident = raw["mean_confidence"] >= floor
            primary, label = (raw, "raw") if confident else (piped, "pipeline_full")
            ocr_note[doc.doc_id] = f"{label} (raw confidence {raw['mean_confidence']:.1f})"
            kind = doc.kind.value if hasattr(doc.kind, "value") else str(doc.kind)
            if self.config.agent.document_types == "classifier":
                declared = kind
                guess = self._call(
                    trace, "classify", "classify_document", {"image": {"path": doc.image_path}}
                )
                kind = guess.get("doc_type", declared) if "kind" not in guess else declared
                gates.append(
                    Gate(
                        name=f"document_type:{doc.doc_id}",
                        passed=kind == declared,
                        detail=f"classifier says {kind}, bundle declares {declared}",
                    )
                )

            extracted = self._call(
                trace,
                "extract",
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
                "extract",
                "extract_fields",
                {
                    "doc_type": kind,
                    "text": (piped if confident else raw)["text"],
                    "doc_id": doc.doc_id,
                },
            )
            fields = {f["key"]: f["value"] for f in extracted.get("fields", ())}
            second = {f["key"]: f["value"] for f in other.get("fields", ())}
            for f in extracted.get("fields", ()):
                if f["value"]:
                    start, end = f.get("span_start"), f.get("span_end")
                    ok = start is not None and label_adjacent(
                        primary["text"], kind, f["key"], start, window
                    )
                    spans[(doc.doc_id, f["key"])] = (kind, f["value"], start, end, bool(ok))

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
                if amounts_disagree(fields.get(k), second.get(k), tol)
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
            decisive = DECISIVE_AMOUNT.get(kind)
            if decisive:
                both = parse_amount(fields.get(decisive)) is not None and (
                    parse_amount(second.get(decisive)) is not None
                )
                gates.append(
                    Gate(
                        name=f"amount_corroboration:{doc.doc_id}",
                        passed=both,
                        detail=f"{decisive} read twice"
                        if both
                        else f"{decisive} has only a single OCR read",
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
        trace.step("decide", tool="rule_engine")
        verdict = self.tools._rules().evaluate(claim, seen_claim_numbers)
        decision = Decision(verdict.decision)
        rule_decision = decision.value
        rule_ids = tuple(verdict.rule_ids)

        # Evidence: what the firing rules looked at, plus the required fields.
        wanted = {(e.doc_id, e.field) for h in verdict.hits for e in h.evidence if e.doc_id} | {
            (r.doc_id, k) for r in records for k in REQUIRED_FIELDS.get(r.kind.value, ())
        }
        evidence = tuple(
            EvidenceSpan(
                doc_id=d,
                field=k,
                value=spans[(d, k)][1],
                start=spans[(d, k)][2],
                end=spans[(d, k)][3],
                label_adjacent=spans[(d, k)][4],
            )
            for d, k in sorted(wanted)
            if (d, k) in spans
        )
        loose = [f"{e.doc_id}.{e.field}" for e in evidence if not e.label_adjacent]
        gates.append(
            Gate(
                name="evidence_label_adjacent",
                passed=not loose,
                detail=f"value not next to its label: {loose}" if loose else "all spans adjacent",
            )
        )

        # Retrieval: a decision must cite clauses the retriever actually returned.
        cited = rule_ids or ("POL-021",)
        queries = [h.message for h in verdict.hits if h.rule_id in cited] or [SUPPORT_QUERY]
        retrieved: set[str] = set()
        supported = True
        for query in queries:
            found = self._call(
                trace, "retrieve", "search_policy_rules", {"query": query, "top_k": 5}
            )
            retrieved |= {c["clause_id"] for c in found.get("clauses", ())}
            supported &= bool(found.get("supported"))
        corpus = {cid: c.text for cid, c in self.tools._retrieval_index().chunks.items()}
        trace.step("ground")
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
        # the verdict must not stand -- in *either* direction (bundles 047, 063).
        if failed and decision is not Decision.ESCALATE:
            decision = Decision.ESCALATE
        # The decision is final from here. Nothing below can change it.
        final = decision.value
        hits = [
            {
                "rule_id": h.rule_id,
                "message": h.message,
                "evidence": [f"{e.field}={e.value}" for e in h.evidence],
            }
            for h in verdict.hits
        ]
        shown = {c: (clause_override or {}).get(c, corpus.get(c, "")) for c in cited}
        template = template_explanation(
            final, hits, failed if decision is Decision.ESCALATE else (), cited
        )
        trace.step("explain", mode=self.config.agent.explanation)
        explanation = Explanation(text=template, source="template")
        if self.explainer is not None and self.config.agent.explanation == "llm":
            explanation = self.explainer.explain(final, hits, shown, template, failed)
        trace.step("done", decision=final, gates_failed=list(failed))
        return AgentDecision(
            bundle_id=stored.bundle_id,
            decision=final,
            rule_ids=rule_ids,
            rule_decision=rule_decision,
            retrieved=tuple(sorted(retrieved)),
            cited_rule_ids=tuple(cited),
            evidence=evidence,
            gates=tuple(gates),
            escalated_by=failed if decision is Decision.ESCALATE else (),
            groundedness=report,
            explanation=explanation,
            ocr=ocr_note,
            trace=(*trace.tools,),
            hits=tuple({"rule_id": h["rule_id"], "message": h["message"]} for h in hits),
            events=tuple(trace.events),
        )

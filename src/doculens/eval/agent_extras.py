"""Failure analysis, classifier tracing and the live explanation sample.

Kept apart from :mod:`doculens.eval.agent_eval` because the headline there is
API-free and reproducible, while the explanation sample calls a real model and
must never share a table with it.
"""

from __future__ import annotations

import dataclasses
import json
import logging

import cv2
import pandas as pd

from doculens.agent import AMOUNT_FIELDS, IntakeAgent, amounts_disagree
from doculens.config import Config
from doculens.data.bundles import claim_number_history, load_bundle

logger = logging.getLogger(__name__)


def amount_detail(agent: IntakeAgent, bundle_id: str) -> list[dict[str, str]]:
    """List, per document, the amount fields the two OCR reads disagree on.

    Args:
        agent: A workflow whose cache holds the bundle's reads.
        bundle_id: Bundle to inspect.

    Returns:
        One entry per disagreeing field with both values and the printed one.
    """
    config = agent.config
    stored = load_bundle(config.paths.bundles_dir / bundle_id).bundle
    out = []
    for doc in stored.documents:
        kind = doc.kind.value
        path = config.paths.root / (doc.image_path or "")
        ident = (doc.doc_id, doc.degradation, int(doc.level))
        raw = agent.cache.get(path, config.ocr.engine, "raw", ident)
        piped = agent.cache.get(path, config.ocr.engine, "pipeline_full", ident)
        if raw is None or piped is None or kind not in AMOUNT_FIELDS:
            continue
        a = agent.tools.call_tool("extract_fields", {"doc_type": kind, "text": raw["text"]})
        b = agent.tools.call_tool("extract_fields", {"doc_type": kind, "text": piped["text"]})
        va = {f["key"]: f["value"] for f in a.get("fields", ())}
        vb = {f["key"]: f["value"] for f in b.get("fields", ())}
        printed = doc.fields if hasattr(doc, "fields") else {}
        for key in AMOUNT_FIELDS[kind]:
            if amounts_disagree(va.get(key), vb.get(key), config.agent.amount_tolerance):
                out.append(
                    {
                        "doc": doc.doc_id,
                        "field": key,
                        "raw": str(va.get(key)),
                        "pipeline": str(vb.get(key)),
                        "printed": str(printed.get(key)),
                    }
                )
    return out


def classifier_pages(config: Config, bundle_ids) -> pd.DataFrame:
    """Classify every page of the given bundles with the serving classifier.

    Args:
        config: Validated configuration.
        bundle_ids: Bundles whose pages to classify.

    Returns:
        One row per page: true layout, predicted layout, confidence.
    """
    from doculens.vision.registry import build_classifier, serving_path

    name = config.classifier.model
    classifier = build_classifier(config, name)
    classifier.load(serving_path(config, name))
    rows = []
    for bundle_id in bundle_ids:
        for doc in load_bundle(config.paths.bundles_dir / bundle_id).bundle.documents:
            page = cv2.imread(str(config.paths.root / (doc.image_path or "")))
            prediction = classifier.predict(page)
            rows.append(
                {
                    "bundle_id": bundle_id,
                    "doc_id": doc.doc_id,
                    "true": doc.kind.value,
                    "predicted": prediction.doc_type,
                    "confidence": prediction.confidence,
                    "model": prediction.model_version,
                }
            )
    return pd.DataFrame(rows)


def stratified_sample(frame: pd.DataFrame, n: int, seed: int = 42) -> list[str]:
    """Pick ``n`` bundle ids, spread as evenly as possible over decisions.

    Args:
        frame: Decisions with ``bundle_id`` and ``decision``.
        n: Sample size.
        seed: Draw seed.

    Returns:
        Bundle ids.
    """
    groups = {d: g["bundle_id"].tolist() for d, g in frame.groupby("decision")}
    order = sorted(groups, key=lambda d: len(groups[d]))
    chosen: list[str] = []
    left = n
    for i, decision in enumerate(order):
        take = min(len(groups[decision]), -(-left // (len(order) - i)))
        pool = pd.Series(groups[decision]).sample(n=take, random_state=seed)
        chosen += pool.tolist()
        left -= take
    return sorted(chosen)


def explanation_sample(
    config: Config,
    bundle_ids: list[str],
    token_cap: int = 60000,
    project_limit: int = 40000,
    on_projection=None,
) -> pd.DataFrame:
    """Explain each bundle's decision with the live model, within a budget.

    The decision comes from the deterministic workflow first; the model only
    writes the explanation, which is validated and falls back to the template.

    Args:
        config: Configuration whose ``llm`` section names the live model.
        bundle_ids: Bundles to explain.
        token_cap: Hard cap enforced by the client's daily budget.
        project_limit: Projected total above which the sample is cut.
        on_projection: Called with ``(measured, projected, planned)`` after the
            first two calls.

    Returns:
        One row per bundle with source, detail and tokens.
    """
    from doculens.explain import LLMExplainer
    from doculens.llm.limits import DailyBudget
    from doculens.llm.registry import build_client

    budget = DailyBudget(
        requests_per_day=200,
        tokens_per_day=token_cap,
        state_path=config.paths.root / config.llm.budget_path,
    )
    client = build_client(config, budget=budget)
    live = dataclasses.replace(config, agent=dataclasses.replace(config.agent, explanation="llm"))
    agent = IntakeAgent(live, explainer=LLMExplainer(client))
    manifest = pd.read_csv(config.paths.manifest_bundles)
    rows, plan, measured = [], list(bundle_ids), []
    for index, bundle_id in enumerate(plan):
        if index == 2:
            projected = int(sum(measured) / 2 * len(plan))
            if on_projection:
                on_projection(measured, projected, len(plan))
            if projected > project_limit:
                plan = plan[: max(2, int(project_limit / (sum(measured) / 2)))]
                if index >= len(plan):
                    break
        before = client.usage().total_tokens
        result = agent.decide(bundle_id, claim_number_history(manifest, bundle_id))
        used = client.usage().total_tokens - before
        if index < 2:
            measured.append(used)
        rows.append(
            {
                "bundle_id": bundle_id,
                "decision": result.decision,
                "explanation_source": result.explanation.source,
                "detail": result.explanation.detail,
                "tokens": used,
                "model": client.model,
            }
        )
    return pd.DataFrame(rows)


def load_gates(frame: pd.DataFrame, bundle_id: str) -> list[dict]:
    """Return the stored gates of one bundle."""
    return json.loads(frame.loc[frame["bundle_id"] == bundle_id, "gates"].iloc[0])


FAILURE_CASES = (
    "bundle_019", "bundle_025", "bundle_059", "bundle_035",
    "bundle_004", "bundle_049", "bundle_177", "bundle_170",
)  # fmt: skip
"""The four bundles named in the brief plus four chosen by failure type from
the test decisions: a wrong rule-engine ACCEPT caught by gates (004), a skewed
page lost to the confidence gate (049), a clean page lost to the amount check
(177), and a misread that flipped the rule engine to REJECT (170)."""


def failure_report(
    config: Config, test_decisions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the failure-analysis table and the page-level classifier trace.

    Args:
        config: Validated configuration.
        test_decisions: ``agent_eval_decisions.csv`` from the test run.

    Returns:
        ``(cases, classifier_pages)``. ``cases`` has one row per analysed
        bundle; ``classifier_pages`` has one row per test page.
    """
    manifest = pd.read_csv(config.paths.manifest_bundles)
    agent = IntakeAgent(config)
    cases = []
    for bundle_id in FAILURE_CASES:
        row = manifest[manifest["bundle_id"] == bundle_id].iloc[0]
        result = agent.decide(bundle_id, claim_number_history(manifest, bundle_id))
        cases.append(
            {
                "bundle_id": bundle_id,
                "split": row["split"],
                "scenario": row["scenario"],
                "degradation": f"{row['degradation']} {row['level']}",
                "expected": row["expected_decision"],
                "decision": result.decision,
                "rule_engine_alone": result.rule_decision,
                "failed_gates": ";".join(result.escalated_by),
                "amount_disagreements": json.dumps(amount_detail(agent, bundle_id)),
            }
        )
    pages = classifier_pages(config, test_decisions["bundle_id"])
    return pd.DataFrame(cases), pages

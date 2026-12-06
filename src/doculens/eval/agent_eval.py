"""End-to-end evaluation of the guarded agent workflow (the evaluation).

Everything here is API-free: OCR comes from the cache seeded by the stored
transcripts, extraction is the rules extractor, and the decision is the
deterministic rule engine plus the safety gates. Ablations that only remove a
gate or the rule layer are computed *exactly* from stored decisions (the final
decision is a pure function of the rule engine's verdict and the gate
outcomes); only the OCR-source ablation re-runs the agent.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Sequence

import pandas as pd

from doculens.agent import IntakeAgent
from doculens.config import Config
from doculens.data.bundles import claim_number_history, load_bundle

logger = logging.getLogger(__name__)

DECISIONS = ("ACCEPT", "ESCALATE", "REJECT")
SEEN_TEST = (
    "bundle_001",
    "bundle_004",
    "bundle_013",
    "bundle_018",
    "bundle_019",
    "bundle_021",
    "bundle_023",
    "bundle_047",
    "bundle_049",
    "bundle_050",
    "bundle_056",
    "bundle_060",
    "bundle_063",
    "bundle_064",
    "bundle_071",
    "bundle_077",
)
"""Test bundles seen during development, as listed in docs/DESIGN_DECISIONS.md (agent workflow)."""

AMOUNT_GATES = ("amount_crosscheck", "amount_corroboration")
RAG_GATES = ("retrieval_support", "citations_grounded")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a proportion.

    Args:
        k: Successes.
        n: Trials.
        z: Normal quantile.

    Returns:
        ``(low, high)``; ``(nan, nan)`` when ``n`` is zero.
    """
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def run_agent(config: Config, split: str = "test", limit: int | None = None) -> pd.DataFrame:
    """Decide every bundle of a split with the workflow.

    Args:
        config: Configuration (its ``agent`` block decides the variant).
        split: Split name.
        limit: Decide only the first N bundles (smoke tests).

    Returns:
        One row per bundle, gates and verdicts as JSON.
    """
    manifest = pd.read_csv(config.paths.manifest_bundles)
    agent = IntakeAgent(config)
    rows = []
    chosen = manifest[manifest["split"] == split]
    for row in (chosen.head(limit) if limit else chosen).itertuples(index=False):
        result = agent.decide(row.bundle_id, claim_number_history(manifest, row.bundle_id))
        rows.append(
            {
                "bundle_id": row.bundle_id,
                "expected": row.expected_decision,
                "decision": result.decision,
                "rule_decision": result.rule_decision,
                "rule_ids": ";".join(result.rule_ids),
                "cited": ";".join(result.cited_rule_ids),
                "retrieved": ";".join(result.retrieved),
                "degradation": row.degradation,
                "level": int(row.level),
                "scenario": row.scenario,
                "gates": json.dumps([g.model_dump() for g in result.gates]),
                "ocr": json.dumps(result.ocr),
            }
        )
    return pd.DataFrame(rows)


def failed_names(gates_json: str) -> list[str]:
    """Names of the failed gates in a stored row."""
    return [g["name"] for g in json.loads(gates_json) if not g["passed"]]


def recompute(
    frame: pd.DataFrame, disabled: Sequence[str] = (), use_rules: bool = True
) -> pd.Series:
    """Recompute final decisions with some gates removed, or without rules.

    Args:
        frame: Output of :func:`run_agent`.
        disabled: Gate-name prefixes to ignore (``amount_crosscheck`` ...).
        use_rules: ``False`` drops the rule layer: the verdict is ACCEPT unless
            a gate fails, in which case ESCALATE.

    Returns:
        The decision per row.
    """
    out = []
    for row in frame.itertuples(index=False):
        failed = [n for n in failed_names(row.gates) if n.split(":")[0] not in disabled]
        base = row.rule_decision if use_rules else "ACCEPT"
        out.append("ESCALATE" if failed and base != "ESCALATE" else base)
    return pd.Series(out, index=frame.index)


def headline(expected: Sequence[str], predicted: Sequence[str]) -> dict[str, float]:
    """The safety-relevant rates with Wilson intervals.

    Args:
        expected: Labels.
        predicted: System decisions.

    Returns:
        Counts, rates and intervals. ``false_accept_share`` is the share of
        system ACCEPTs that were wrong (NaN if there were none);
        ``false_accept_rate`` is wrong ACCEPTs over bundles that must not be
        accepted.
    """
    e, p = list(expected), list(predicted)
    n = len(e)
    pred_acc = sum(x == "ACCEPT" for x in p)
    true_acc = sum(x == "ACCEPT" for x in e)
    wrong = sum(a == "ACCEPT" and b != "ACCEPT" for a, b in zip(p, e, strict=True))
    tp = sum(a == "ACCEPT" and b == "ACCEPT" for a, b in zip(p, e, strict=True))
    unnec = sum(a == "ESCALATE" and b == "ACCEPT" for a, b in zip(p, e, strict=True))
    f1s = []
    for c in DECISIONS:
        tpc = sum(a == c and b == c for a, b in zip(p, e, strict=True))
        pc, rc = sum(x == c for x in p), sum(x == c for x in e)
        prec, rec = (tpc / pc if pc else 0.0), (tpc / rc if rc else 0.0)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    out: dict[str, float] = {
        "n": n,
        "n_system_accept": pred_acc,
        "n_true_accept": true_acc,
        "false_accepts": wrong,
        "false_accept_share": wrong / pred_acc if pred_acc else math.nan,
        "false_accept_rate": wrong / (n - true_acc) if n - true_acc else math.nan,
        "accept_recall": tp / true_acc if true_acc else math.nan,
        "unnecessary_escalation": unnec / true_acc if true_acc else math.nan,
        "accuracy": sum(a == b for a, b in zip(p, e, strict=True)) / n if n else math.nan,
        "macro_f1": sum(f1s) / len(f1s),
    }
    for key, k, d in (
        ("false_accept_share", wrong, pred_acc),
        ("false_accept_rate", wrong, n - true_acc),
        ("accept_recall", tp, true_acc),
        ("unnecessary_escalation", unnec, true_acc),
        ("accuracy", sum(a == b for a, b in zip(p, e, strict=True)), n),
    ):
        out[f"{key}_lo"], out[f"{key}_hi"] = wilson(k, d)
    return out


def per_class(expected: Sequence[str], predicted: Sequence[str]) -> pd.DataFrame:
    """Precision, recall and F1 per decision class."""
    rows = []
    for c in DECISIONS:
        tp = sum(a == c and b == c for a, b in zip(predicted, expected, strict=True))
        pp, tt = sum(x == c for x in predicted), sum(x == c for x in expected)
        prec, rec = (tp / pp if pp else 0.0), (tp / tt if tt else 0.0)
        rows.append(
            {
                "class": c,
                "support": tt,
                "precision": prec,
                "recall": rec,
                "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            }
        )
    return pd.DataFrame(rows)


def ground_truth_decisions(config: Config, bundle_ids: Iterable[str]) -> dict[str, str]:
    """Run the rule engine on the stored, exact fields (the upper bound).

    Args:
        config: Validated configuration.
        bundle_ids: Bundles to decide, in manifest order.

    Returns:
        ``bundle_id -> decision``.
    """
    from doculens.services.tools import DocuLensTools

    manifest = pd.read_csv(config.paths.manifest_bundles)
    engine = DocuLensTools(config)._rules()
    out = {}
    for bundle_id in bundle_ids:
        stored = load_bundle(config.paths.bundles_dir / bundle_id).bundle
        out[bundle_id] = engine.evaluate(
            stored, claim_number_history(manifest, bundle_id)
        ).decision.value
    return out


def ocr_gate_recall(config: Config, bundle_ids: Iterable[str]) -> dict[str, float]:
    """Recall of the raw-confidence gate against pages with raw CER above 10%.

    Args:
        config: Validated configuration.
        bundle_ids: Bundles whose pages count.

    Returns:
        Counts, recall and false-flag rate with Wilson intervals.
    """
    frame = pd.read_csv(config.paths.outputs_dir / "ocr_eval" / "bundles_test.csv")
    frame = frame[(frame["method"] == "tesseract_raw") & (frame["status"] == "ok")]
    frame = frame[frame["doc_id"].str.rsplit("_", n=1).str[0].isin(set(bundle_ids))]
    bad = frame["cer"] > 0.10
    flagged = frame["mean_confidence"] < config.agent.min_raw_confidence
    k_rec, n_bad = int((bad & flagged).sum()), int(bad.sum())
    k_ff, n_good = int((~bad & flagged).sum()), int((~bad).sum())
    lo, hi = wilson(k_rec, n_bad)
    flo, fhi = wilson(k_ff, n_good)
    return {
        "pages": len(frame),
        "bad_pages": n_bad,
        "recall": k_rec / n_bad if n_bad else math.nan,
        "recall_lo": lo,
        "recall_hi": hi,
        "false_flag": k_ff / n_good if n_good else math.nan,
        "false_flag_lo": flo,
        "false_flag_hi": fhi,
    }


def _row(name: str, subset: str, expected, predicted, extra: dict | None = None) -> dict:
    """One labelled headline row."""
    return {"system": name, "subset": subset, **headline(expected, predicted), **(extra or {})}


def evaluate_all(
    config: Config, split: str = "test", limit: int | None = None
) -> dict[str, pd.DataFrame]:
    """Run the whole API-free evaluation on the test split, once.

    Args:
        config: Validated configuration.
        split: ``test`` for the report; ``val`` to smoke-test the code.
        limit: Bundles per run, for smoke tests only.

    Returns:
        Named result tables (also what the CLI writes to ``results/``).
    """
    import dataclasses

    main = run_agent(config, split, limit)
    main["seen"] = main["bundle_id"].isin(SEEN_TEST)
    truth = ground_truth_decisions(config, main["bundle_id"])
    main["ground_truth_rules"] = main["bundle_id"].map(truth)
    subsets = {
        f"all_{len(main)}": main,
        f"unseen_{int((~main['seen']).sum())}": main[~main["seen"]],
    }

    head = []
    for label, sub in subsets.items():
        e = sub["expected"]
        head.append(
            _row("workflow (rules extractor, rule engine, gates)", label, e, sub["decision"])
        )
        head.append(_row("always-ESCALATE", label, e, ["ESCALATE"] * len(sub)))
        head.append(_row("rule engine on ground-truth fields", label, e, sub["ground_truth_rules"]))

    def variant(name: str, decided: pd.Series, subset: pd.DataFrame = main):
        return _row(name, f"all_{len(subset)}", subset["expected"], decided)

    abl = [variant("full workflow", main["decision"])]
    abl.append(variant("without amount cross-check + corroboration", recompute(main, AMOUNT_GATES)))
    abl.append(variant("without OCR-confidence gate", recompute(main, ("ocr_confidence",))))
    abl.append(
        variant(
            "without both amount gates and the confidence gate",
            recompute(main, (*AMOUNT_GATES, "ocr_confidence")),
        )
    )
    abl.append(
        variant(
            "without the RAG gates (retrieval_support, citations_grounded)",
            recompute(main, RAG_GATES),
        )
    )
    abl.append(variant("without the rule layer (gates only)", recompute(main, (), use_rules=False)))
    abl.append(variant("without any gate (rule engine verdict only)", main["rule_decision"]))
    for name, floor, drop in (
        ("OCR: raw only (no fallback)", -1.0, ()),
        ("OCR: pipeline only", 101.0, ("ocr_confidence",)),
    ):
        cfg = dataclasses.replace(
            config, agent=dataclasses.replace(config.agent, min_raw_confidence=floor)
        )
        run = run_agent(cfg, split, limit)
        abl.append(variant(name, recompute(run, drop)))
    abl.append(variant("OCR: raw with pipeline fallback (the workflow)", main["decision"]))

    rows = []
    for deg, sub in main.groupby("degradation"):
        h = headline(sub["expected"], sub["decision"])
        rows.append({"degradation": deg, **h})
    by_deg = pd.DataFrame(rows)

    amount_failed = main["gates"].map(
        lambda g: any(n.split(":")[0] in AMOUNT_GATES for n in failed_names(g))
    )
    only_amount = main["gates"].map(
        lambda g: (
            bool(failed_names(g)) and all(n.split(":")[0] in AMOUNT_GATES for n in failed_names(g))
        )
    )
    cost = pd.DataFrame(
        [
            {
                "bundles_escalated_by_amount_gates": int(
                    (amount_failed & (main["decision"] == "ESCALATE")).sum()
                ),
                "of_which_truly_ACCEPT": int(
                    (
                        amount_failed
                        & (main["expected"] == "ACCEPT")
                        & (main["decision"] == "ESCALATE")
                    ).sum()
                ),
                "of_which_truly_REJECT": int(
                    (
                        amount_failed
                        & (main["expected"] == "REJECT")
                        & (main["decision"] == "ESCALATE")
                    ).sum()
                ),
                "of_which_truly_ESCALATE": int(
                    (
                        amount_failed
                        & (main["expected"] == "ESCALATE")
                        & (main["decision"] == "ESCALATE")
                    ).sum()
                ),
                "wrong_accepts_stopped_only_by_amount_gates": int(
                    (
                        only_amount
                        & (main["rule_decision"] == "ACCEPT")
                        & (main["expected"] != "ACCEPT")
                    ).sum()
                ),
                "n_truly_ACCEPT": int((main["expected"] == "ACCEPT").sum()),
            }
        ]
    )

    # RAG ablation: does the retrieved set contain the clauses the decision cites?
    pairs = [
        (r.bundle_id, c, c in set(str(r.retrieved).split(";")))
        for r in main.itertuples(index=False)
        if r.rule_ids
        for c in str(r.rule_ids).split(";")
    ]
    rag = pd.DataFrame(pairs, columns=["bundle_id", "rule_id", "retrieved"])
    rag_row = pd.DataFrame(
        [
            {
                "pairs": len(rag),
                "recall_of_deciding_rule_ids": float(rag["retrieved"].mean())
                if len(rag)
                else math.nan,
                "lo": wilson(int(rag["retrieved"].sum()), len(rag))[0],
                "hi": wilson(int(rag["retrieved"].sum()), len(rag))[1],
            }
        ]
    )
    gate = (
        pd.DataFrame([ocr_gate_recall(config, main["bundle_id"])])
        if split == "test"
        else pd.DataFrame()
    )
    classes = {
        f"{s}": per_class(sub["expected"], sub["decision"]).assign(subset=s)
        for s, sub in subsets.items()
    }
    coverage = []
    for label, sub in subsets.items():
        bad = sub[sub["expected"] != "ACCEPT"]
        covered = int((bad["decision"] != "ACCEPT").sum())
        lo, hi = wilson(covered, len(bad))
        coverage.append(
            {
                "subset": label,
                "non_ACCEPT_bundles": len(bad),
                "ended_ESCALATE_or_REJECT": covered,
                "share": covered / len(bad) if len(bad) else math.nan,
                "lo": lo,
                "hi": hi,
            }
        )
    return {
        "decisions": main,
        "headline": pd.DataFrame(head),
        "ablations": pd.DataFrame(abl),
        "by_degradation": by_deg,
        "amount_gate_cost": cost,
        "rag_recall": rag_row,
        "ocr_gate": gate,
        "per_class": pd.concat(classes.values(), ignore_index=True),
        "coverage": pd.DataFrame(coverage),
    }


def compare_document_types(config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Second pass on the test split: oracle versus classifier-predicted types.

    This is an ablation with no design change: it runs the *same* workflow with
    ``agent.document_types: classifier`` (the added rule: ESCALATE when the
    predicted type disagrees with the declared one) and compares it with the
    oracle run stored by :func:`evaluate_all`. Nothing is tuned on it.

    Args:
        config: Validated configuration.

    Returns:
        ``(headline, changes)``: the two systems in one table, and one row per
        bundle whose decision differs with the reason.
    """
    import dataclasses

    oracle = pd.read_csv(config.paths.results_dir / "agent_eval_decisions.csv")
    cfg = dataclasses.replace(
        config, agent=dataclasses.replace(config.agent, document_types="classifier")
    )
    predicted = run_agent(cfg, "test")
    rows = [
        _row(
            "oracle document types (stored bundle)",
            "all_92",
            oracle["expected"],
            oracle["decision"],
        ),
        _row(
            "predicted document types (CNN seed 9) + disagreement rule",
            "all_92",
            predicted["expected"],
            predicted["decision"],
        ),
    ]
    merged = oracle[["bundle_id", "expected", "decision"]].merge(
        predicted[["bundle_id", "decision", "gates"]],
        on="bundle_id",
        suffixes=("_oracle", "_predicted"),
    )
    changed = merged[merged["decision_oracle"] != merged["decision_predicted"]].copy()
    changed["why"] = changed["gates"].map(
        lambda g: ";".join(n for n in failed_names(g) if n.startswith("document_type"))
    )
    return pd.DataFrame(rows), changed.drop(columns="gates")

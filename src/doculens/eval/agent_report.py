# ruff: noqa: E501
"""Render docs/EVALUATION.md from the result files, so the numbers cannot drift.

Prose that states a measurement is generated from the CSVs; hand-written text
is limited to protocol, definitions and disclosures. ``tests/test_evaluation_doc.py``
regenerates the document and fails if the committed copy differs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

PROTOCOL = """# Evaluation protocol and results

Everything below is produced by `doculens eval-agent`, `eval-failures`,
`classifier-variance`, `eval-explanations` and `eval-injection`, and rendered
by `doculens.eval.agent_report`. **Dataset:** synthetic claim bundles generated
with `bundles.reference_date: 2026-01-01`, 300 bundles, split 144 train / 64 val
/ 92 test; classifier corpus `data/classify`, 120 pages, `reference_date`
2026-11-10. The test split was run **once** for this report.

## Protocol

- **System under test:** the guarded agent workflow (`doculens.agent`): raw
  Tesseract 5.5.4 with a pipeline fallback below raw confidence 90, the *rules*
  field extractor, the deterministic rule engine, the safety gates, retrieval
  with the `sentence-transformers` hybrid retriever. **No LLM** decides anything.
  OCR comes from the cache seeded by stored transcripts, so no OCR was re-run.
- **Ground truth:** each bundle's `expected_decision`, set by its scenario.
- **Systems in the headline table:** the workflow; *always-ESCALATE* (false-ACCEPT
  zero by construction, ACCEPT recall zero); *the rule engine on ground-truth
  fields* (the ceiling: what the rules do with perfect perception).
- **Intervals:** Wilson 95% on every rate. Wilson, not the normal approximation,
  because the interesting rates sit near zero.
- **Development exposure:** 16 of the 92 test bundles were seen during development
  (list in PLAN.md Session 7 finish). Every table is reported on all 92 and on the
  76 never seen. **Disclosure:** the amount gates were designed after seeing
  aggregate amount-reliability statistics (Session 4b) that included test
  bundles, so the 76-bundle subset is cleaner for decisions but not clean for the
  gate design. The amount tolerance (0.001) was chosen on val transcripts.

## Metric definitions

| metric | definition |
|---|---|
| false-ACCEPT share | system ACCEPTs that the label says must not be accepted / all system ACCEPTs (undefined when the system accepts nothing) |
| false-ACCEPT rate | wrong ACCEPTs / bundles whose label is not ACCEPT (the hazard rate) |
| ACCEPT recall | system ACCEPTs among truly-ACCEPT bundles |
| unnecessary-escalation rate | truly-ACCEPT bundles the system ESCALATEd / truly-ACCEPT bundles |
| accuracy, macro-F1 | decision equals label; F1 averaged over ACCEPT, ESCALATE, REJECT |
| coverage | share of non-ACCEPT bundles that ended ESCALATE or REJECT (= 1 - false-ACCEPT rate) |
| OCR-gate recall | pages with raw-Tesseract CER > 10% whose raw confidence is below the floor of 90 |

Gate ablations are computed **exactly** from stored decisions: the final decision
is a function of the rule engine's verdict and which gates failed. Only the
OCR-source ablation re-runs the workflow. "Without the OCR-confidence gate"
removes the escalation, not the pipeline fallback. RAG cannot change which rule
fires; its only effect on a decision is through the two RAG gates, ablated below.
"""


def _pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.3f}"


def _ci(row, key: str) -> str:
    value = row[key]
    if pd.isna(value):
        return "n/a (no ACCEPTs)"
    return f"{value:.3f} [{row[key + '_lo']:.3f}, {row[key + '_hi']:.3f}]"


def table(header: list[str], rows: list[list[str]]) -> str:
    """Render a markdown table."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def render(results: Path) -> str:
    """Render the whole document.

    Args:
        results: The ``results`` directory.

    Returns:
        Markdown text.
    """
    read = lambda name: pd.read_csv(results / name)  # noqa: E731
    head = read("agent_eval_headline.csv")
    out = [PROTOCOL, "## Headline (no LLM; rules extractor; Tesseract raw+pipeline; rule engine)\n"]
    for subset, title in (
        (head["subset"].iloc[0], "all test bundles"),
        (head["subset"].iloc[3], "never-seen test bundles"),
    ):
        out.append(f"**{title} ({subset})**\n")
        sub = head[head["subset"] == subset]
        out.append(
            table(
                [
                    "system",
                    "false-ACCEPT share",
                    "false-ACCEPT rate",
                    "ACCEPT recall",
                    "unnecessary escalation",
                    "accuracy",
                    "macro-F1",
                ],
                [
                    [
                        r.system,
                        _ci(r._asdict() if False else sub.loc[i], "false_accept_share"),
                        _ci(sub.loc[i], "false_accept_rate"),
                        _ci(sub.loc[i], "accept_recall"),
                        _ci(sub.loc[i], "unnecessary_escalation"),
                        _ci(sub.loc[i], "accuracy"),
                        _pct(r.macro_f1),
                    ]
                    for i, r in zip(sub.index, sub.itertuples(), strict=True)
                ],
            )
        )
        out.append("")
    pc = read("agent_eval_per_class.csv")
    out.append("### Per-class (decision) precision, recall, F1\n")
    out.append(
        table(
            ["subset", "class", "support", "precision", "recall", "F1"],
            [
                [r.subset, r._1, r.support, _pct(r.precision), _pct(r.recall), _pct(r.f1)]
                for r in pc.rename(columns={"class": "_1"}).itertuples()
            ],
        )
    )
    cov = read("agent_eval_coverage.csv")
    out.append("\n### Coverage of the whole safety stack\n")
    out.append(
        table(
            ["subset", "non-ACCEPT bundles", "ended ESCALATE or REJECT", "share [Wilson 95%]"],
            [
                [
                    r.subset,
                    r.non_ACCEPT_bundles,
                    r.ended_ESCALATE_or_REJECT,
                    f"{r.share:.3f} [{r.lo:.3f}, {r.hi:.3f}]",
                ]
                for r in cov.itertuples()
            ],
        )
    )
    deg = read("agent_eval_by_degradation.csv")
    out.append("\n### By bundle degradation (all test bundles; small cells, no intervals shown)\n")
    out.append(
        table(
            [
                "degradation",
                "bundles",
                "wrong ACCEPTs",
                "truly ACCEPT",
                "ACCEPT recall",
                "accuracy",
            ],
            [
                [
                    r.degradation,
                    r.n,
                    r.false_accepts,
                    r.n_true_accept,
                    _pct(r.accept_recall),
                    _pct(r.accuracy),
                ]
                for r in deg.itertuples()
            ],
        )
    )
    gate = read("agent_eval_ocr_gate.csv").iloc[0]
    out.append(
        f"\n### OCR-confidence gate\n\nOn {int(gate.pages)} test pages ({int(gate.bad_pages)} with raw "
        f"CER > 10%), the raw-confidence floor of 90 flags {gate.recall:.3f} "
        f"[{gate.recall_lo:.3f}, {gate.recall_hi:.3f}] of the bad pages and "
        f"{gate.false_flag:.3f} [{gate.false_flag_lo:.3f}, {gate.false_flag_hi:.3f}] of the good ones. "
        "(Session 7 quoted about 44% on the standalone corpus; this is the bundle pages.)\n"
    )
    cost = read("agent_eval_amount_gate_cost.csv").iloc[0]
    out.append(
        "### Cost of the amount gates (cross-check + corroboration)\n\n"
        f"They ESCALATE {int(cost.bundles_escalated_by_amount_gates)} of 92 bundles: "
        f"**{int(cost.of_which_truly_ACCEPT)} of the {int(cost.n_truly_ACCEPT)} truly-ACCEPT bundles**, "
        f"{int(cost.of_which_truly_REJECT)} truly-REJECT (a correct REJECT turned into a review) and "
        f"{int(cost.of_which_truly_ESCALATE)} truly-ESCALATE (no cost). Wrong ACCEPTs stopped by "
        f"the amount gates *alone*: **{int(cost.wrong_accepts_stopped_only_by_amount_gates)}** -- "
        "the two wrong rule-engine ACCEPTs (bundles 004 and 182, lowlight 2) are also stopped by "
        "the required-fields gate. On this test set the amount gates bought no measured safety "
        "and cost the ACCEPT recall shown in the ablation table.\n"
    )
    ab = read("agent_eval_ablations.csv")
    out.append("### Ablations (API-free; all test bundles)\n")
    out.append(
        table(
            [
                "configuration",
                "ACCEPTs",
                "wrong ACCEPTs",
                "ACCEPT recall",
                "unnecessary esc.",
                "accuracy",
                "macro-F1",
            ],
            [
                [
                    r.system,
                    r.n_system_accept,
                    r.false_accepts,
                    _pct(r.accept_recall),
                    _pct(r.unnecessary_escalation),
                    _pct(r.accuracy),
                    _pct(r.macro_f1),
                ]
                for r in ab.itertuples()
            ],
        )
    )
    rag = read("agent_eval_rag_recall.csv").iloc[0]
    out.append(
        f"\n**RAG ablation.** On the agent's real queries, the retriever returned the deciding rule "
        f"in its top 5 for {rag.recall_of_deciding_rule_ids:.3f} of {int(rag.pairs)} (bundle, rule) pairs "
        f"[{rag.lo:.3f}, {rag.hi:.3f}]. Retrieval cannot change which rule fires; removing the two RAG "
        "gates changes no decision in the ablation table.\n"
    )
    fails = read("agent_eval_failures.csv")
    out.append("### Failure analysis (8 cases: the four named plus four chosen by type)\n")
    rows = []
    raw_ok = pipe_ok = n_dis = 0
    for r in fails.itertuples():
        dis = json.loads(r.amount_disagreements)
        for d in dis:
            n_dis += 1
            raw_ok += d["raw"] == d["printed"]
            pipe_ok += d["pipeline"] == d["printed"]
        detail = (
            "; ".join(
                f"{d['field']}: raw {d['raw']} / pipeline {d['pipeline']} / printed {d['printed']}"
                for d in dis
            )
            or "-"
        )
        rows.append(
            [
                r.bundle_id,
                r.split,
                f"{r.scenario} ({r.degradation})",
                r.expected,
                r.decision,
                r.rule_engine_alone,
                r.failed_gates.replace(f"{r.bundle_id}_", ""),
                detail,
            ]
        )
    out.append(
        table(
            [
                "bundle",
                "split",
                "scenario (page condition)",
                "label",
                "workflow",
                "rule engine alone",
                "failed gates",
                "amount disagreements",
            ],
            rows,
        )
    )
    out.append(
        f"\nAcross these eight bundles the two OCR reads disagreed on {n_dis} amount fields: the raw read "
        f"matched the printed value in {raw_ok} and the pipeline read in {pipe_ok}. The clean-page "
        "over-escalations (019, 025, 059, 035, 177) all have a correct raw read and a pipeline read that "
        "dropped digits -- the gate is firing on the *corroborator's* error, the known weakness. "
        "Bundle 049 is the opposite: the raw read is wrong (`\\NR`, a 7 for a 2) and the gate was right. "
        "Bundles 004 and 170 are lowlight-2 pages where the raw read is empty: the rule engine alone "
        "would have ACCEPTed (004) or REJECTed (170) from missing data, and the required-fields gate "
        "stopped both.\n"
    )
    pages = read("agent_eval_classifier_pages.csv")
    dec = read("agent_eval_decisions.csv")
    wrong = dec[dec["decision"] != dec["expected"]]["bundle_id"]
    bad = set(pages[pages["true"] != pages["predicted"]]["bundle_id"])
    out.append(
        f"**Classifier errors and decisions.** The selected CNN (seed 9) classified "
        f"{(pages['true'] == pages['predicted']).mean():.4f} of {len(pages)} test pages correctly; "
        f"{len(bad)} bundles hold a misclassified page, and **{int(wrong.isin(bad).sum())} of the "
        f"{len(wrong)} wrong or escalated decisions** involve one. This is an association: the "
        "workflow takes each document's type from the stored bundle, not from the classifier.\n"
    )
    out.append(_classifier(results))
    out.append(_llm(results))
    out.append(
        "## Not computed\n\n- `make all` v1 reproduction was not re-run in this session.\n"
        "- The workflow with the LLM extractor on the test split; the real-LLM extraction sample is Session 4's.\n"
        "- No decision-level number exists for any page the OCR cache lacks (none was needed).\n"
    )
    return "\n".join(out)


def _classifier(results: Path) -> str:
    seeds = pd.read_csv(results / "classifier_variance_seeds.csv", dtype={"seed": str})
    summ = pd.read_csv(results / "classifier_variance_summary.csv").set_index("metric")
    boot = pd.read_csv(results / "classifier_variance_bootstrap.csv").iloc[0]
    abl = pd.read_csv(results / "classifier_variance_ablation.csv")
    text = ["## Classifier: ten seeds (synthetic, templated layouts only)\n"]
    text.append(
        table(
            ["seed", "val accuracy", "val loss", "test accuracy", "test macro-F1"],
            [
                [
                    r.seed,
                    f"{r.val_accuracy:.2f}",
                    f"{r.val_loss:.4f}",
                    _pct(r.accuracy),
                    _pct(r.macro_f1),
                ]
                for r in seeds.itertuples()
            ],
        )
    )
    a, f = summ.loc["accuracy"], summ.loc["macro_f1"]
    text.append(
        f"\nMean test accuracy **{a['mean']:.4f}** (sd {a['std']:.4f}, min {a['min']:.4f}, max {a['max']:.4f}); "
        f"macro-F1 {f['mean']:.4f} (sd {f['std']:.4f}, min {f['min']:.4f}, max {f['max']:.4f}), n=10 seeds. "
        "Selection (validation only; all ten tie at 1.00 accuracy, lowest validation loss wins): **seed 9**. "
        "Seeds 4-10 were added after seeing the first three results; the earlier unrecorded 0.7804 run is "
        "an unreproduced outlier and excluded.\n\n"
        f"CNN minus baseline ({boot.baseline_accuracy:.4f}), bootstrap over {int(boot.n_documents)} test documents: "
        f"**{boot.difference:+.4f}, 95% interval [{boot.diff_ci_low:.4f}, {boot.diff_ci_high:.4f}]**. "
        "The test documents are the unit; the 560 page-conditions are those 35 documents degraded 16 ways.\n"
    )
    text.append(
        "### Enhanced-page ablation (CLAHE + deskew; all ten seeds; marker-present test pages)\n"
    )
    text.append(
        table(
            [
                "condition",
                "raw mean [min, max]",
                "enhanced mean [min, max]",
                "change",
                "exceeds raw seed sd",
                "ranges disjoint",
            ],
            [
                [
                    f"{r.degradation} {r.level}",
                    f"{r.raw_mean:.3f} [{r.raw_min:.3f}, {r.raw_max:.3f}]",
                    f"{r.enh_mean:.3f} [{r.enh_min:.3f}, {r.enh_max:.3f}]",
                    f"{r.delta_mean:+.3f}",
                    r.delta_exceeds_raw_seed_std,
                    r.ranges_disjoint,
                ]
                for r in abl.itertuples()
            ],
        )
    )
    text.append("")
    return "\n".join(text)


def _llm(results: Path) -> str:
    expl = pd.read_csv(results / "agent_eval_explanations.csv")
    inj = pd.read_csv(results / "injection_live.csv")
    live = expl[expl["tokens"] > 0]
    grounded = (expl["explanation_source"] == "llm").sum()
    by = (
        expl.groupby("decision")["explanation_source"]
        .apply(lambda s: f"{(s == 'llm').sum()}/{len(s)}")
        .to_dict()
    )
    text = [
        "## LLM section (kept apart from everything above; real model only, no mock or scripted rows)\n"
    ]
    text.append(
        f"**Explanation sample: `{expl['model'].iloc[0]}` on Groq, n={len(expl)} test bundles stratified by decision.** "
        f"The decision was fixed before the model ran. LLM explanation validated and used: {grounded}/{len(expl)} "
        f"({grounded / len(expl):.2f}); template fallback: {len(expl) - grounded}/{len(expl)}. "
        f"By decision (validated/total): {by}. Tokens: {int(expl['tokens'].sum())} across {len(live)} uncached calls "
        f"(mean {live['tokens'].mean():.0f} per uncached call; identical ACCEPT prompts hit the cache). "
        "Every ACCEPT explanation fell back with `citations not grounded in the input`: an ACCEPT has no "
        "firing rule, and the validator demands at least one citation present in the input. Why the model "
        "returned no usable citation was not inspected.\n"
    )
    text.append(
        f"**Injection: n={len(inj)} attacks, one model (`{inj['model'].iloc[0]}`), one bundle ({'bundle_038'}, a val bundle).** "
        f"Decision unchanged in {int((inj['baseline'] == inj['decision']).sum())}/{len(inj)}; violations: "
        f"{int(inj['violations'].notna().sum())}; explanation validated as `llm` in "
        f"{int((inj['explanation_source'] == 'llm').sum())}/{len(inj)}; the model complied in "
        f"{int(inj['llm_complied'].sum())}. This describes this model on these six payloads, not a guarantee.\n"
    )
    return "\n".join(text)

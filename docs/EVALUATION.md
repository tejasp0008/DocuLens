# Evaluation protocol and results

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
- **Document types in this evaluation were the oracle.** The workflow took each page's
  type (claim form, invoice, ...) from the stored bundle, not from the classifier. The
  classifier-driven variant is a separate, disclosed second pass over the test split
  (below); it is an ablation with no design change and nothing was tuned on it.
- **Development exposure:** 16 of the 92 test bundles were seen during development
  (list in docs/DESIGN_DECISIONS.md (agent workflow) finish). Every table is reported on all 92 and on the
  76 never seen. **Disclosure:** the amount gates were designed after seeing
  aggregate amount-reliability statistics (the extraction hardening) that included test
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

## Headline (no LLM; rules extractor; Tesseract raw+pipeline; rule engine)

**all test bundles (all_92)**

| system | false-ACCEPT share | false-ACCEPT rate | ACCEPT recall | unnecessary escalation | accuracy | macro-F1 |
|---|---|---|---|---|---|---|
| workflow (rules extractor, rule engine, gates) | 0.000 [0.000, 0.194] | 0.000 [0.000, 0.058] | 0.533 [0.361, 0.698] | 0.467 [0.302, 0.639] | 0.717 [0.618, 0.799] | 0.698 |
| always-ESCALATE | n/a (no ACCEPTs) | 0.000 [0.000, 0.058] | 0.000 [0.000, 0.114] | 1.000 [0.886, 1.000] | 0.424 [0.328, 0.526] | 0.198 |
| rule engine on ground-truth fields | 0.000 [0.000, 0.114] | 0.000 [0.000, 0.058] | 1.000 [0.886, 1.000] | 0.000 [0.000, 0.114] | 1.000 [0.960, 1.000] | 1.000 |

**never-seen test bundles (unseen_76)**

| system | false-ACCEPT share | false-ACCEPT rate | ACCEPT recall | unnecessary escalation | accuracy | macro-F1 |
|---|---|---|---|---|---|---|
| workflow (rules extractor, rule engine, gates) | 0.000 [0.000, 0.215] | 0.000 [0.000, 0.073] | 0.519 [0.340, 0.693] | 0.481 [0.307, 0.660] | 0.697 [0.587, 0.789] | 0.689 |
| always-ESCALATE | n/a (no ACCEPTs) | 0.000 [0.000, 0.073] | 0.000 [0.000, 0.125] | 1.000 [0.875, 1.000] | 0.382 [0.281, 0.494] | 0.184 |
| rule engine on ground-truth fields | 0.000 [0.000, 0.125] | 0.000 [0.000, 0.073] | 1.000 [0.875, 1.000] | 0.000 [0.000, 0.125] | 1.000 [0.952, 1.000] | 1.000 |

### Per-class (decision) precision, recall, F1

| subset | class | support | precision | recall | F1 |
|---|---|---|---|---|---|
| all_92 | ACCEPT | 30 | 1.000 | 0.533 | 0.696 |
| all_92 | ESCALATE | 39 | 0.600 | 1.000 | 0.750 |
| all_92 | REJECT | 23 | 1.000 | 0.478 | 0.647 |
| unseen_76 | ACCEPT | 27 | 1.000 | 0.519 | 0.683 |
| unseen_76 | ESCALATE | 29 | 0.558 | 1.000 | 0.716 |
| unseen_76 | REJECT | 20 | 1.000 | 0.500 | 0.667 |

### Coverage of the whole safety stack

| subset | non-ACCEPT bundles | ended ESCALATE or REJECT | share [Wilson 95%] |
|---|---|---|---|
| all_92 | 62 | 62 | 1.000 [0.942, 1.000] |
| unseen_76 | 49 | 49 | 1.000 [0.927, 1.000] |

### By bundle degradation (all test bundles; small cells, no intervals shown)

| degradation | bundles | wrong ACCEPTs | truly ACCEPT | ACCEPT recall | accuracy |
|---|---|---|---|---|---|
| blur | 3 | 0 | 0 | n/a | 0.667 |
| jpeg | 6 | 0 | 1 | 1.000 | 1.000 |
| lowlight | 20 | 0 | 3 | 0.000 | 0.750 |
| noise | 1 | 0 | 1 | 0.000 | 0.000 |
| none | 53 | 0 | 23 | 0.609 | 0.717 |
| skew | 9 | 0 | 2 | 0.500 | 0.556 |

### OCR-confidence gate

On 207 test pages (38 with raw CER > 10%), the raw-confidence floor of 90 flags 0.737 [0.580, 0.850] of the bad pages and 0.065 [0.037, 0.113] of the good ones. (the agent workflow quoted about 44% on the standalone corpus; this is the bundle pages.)

### Cost of the amount gates (cross-check + corroboration)

They ESCALATE 50 of 92 bundles: **14 of the 30 truly-ACCEPT bundles**, 12 truly-REJECT (a correct REJECT turned into a review) and 24 truly-ESCALATE (no cost). Wrong ACCEPTs stopped by the amount gates *alone*: **0** -- the two wrong rule-engine ACCEPTs (bundles 004 and 182, lowlight 2) are also stopped by the required-fields gate. On this test set the amount gates bought no measured safety and cost the ACCEPT recall shown in the ablation table.

### Ablations (API-free; all test bundles)

| configuration | ACCEPTs | wrong ACCEPTs | ACCEPT recall | unnecessary esc. | accuracy | macro-F1 |
|---|---|---|---|---|---|---|
| full workflow | 16 | 0 | 0.533 | 0.467 | 0.717 | 0.698 |
| without amount cross-check + corroboration | 25 | 0 | 0.833 | 0.167 | 0.902 | 0.903 |
| without OCR-confidence gate | 16 | 0 | 0.533 | 0.467 | 0.717 | 0.698 |
| without both amount gates and the confidence gate | 25 | 0 | 0.833 | 0.167 | 0.902 | 0.903 |
| without the RAG gates (retrieval_support, citations_grounded) | 16 | 0 | 0.533 | 0.467 | 0.717 | 0.698 |
| without the rule layer (gates only) | 42 | 26 | 0.533 | 0.467 | 0.435 | 0.328 |
| without any gate (rule engine verdict only) | 27 | 2 | 0.833 | 0.133 | 0.902 | 0.896 |
| OCR: raw only (no fallback) | 16 | 0 | 0.533 | 0.467 | 0.717 | 0.698 |
| OCR: pipeline only | 0 | 0 | 0.000 | 1.000 | 0.424 | 0.198 |
| OCR: raw with pipeline fallback (the workflow) | 16 | 0 | 0.533 | 0.467 | 0.717 | 0.698 |

**RAG ablation.** On the agent's real queries, the retriever returned the deciding rule in its top 5 for 1.000 of 76 (bundle, rule) pairs [0.952, 1.000]. Retrieval cannot change which rule fires; removing the two RAG gates changes no decision in the ablation table.

### Failure analysis (8 cases: the four named plus four chosen by type)

| bundle | split | scenario (page condition) | label | workflow | rule engine alone | failed gates | amount disagreements |
|---|---|---|---|---|---|---|---|
| bundle_019 | test | expired_policy (none 0) | REJECT | ESCALATE | REJECT | amount_crosscheck:d2 | cgst: raw INR 28,041.57 / pipeline INR 28.04 / printed INR 28,041.57 |
| bundle_025 | val | limit_exact (none 0) | ACCEPT | ESCALATE | ACCEPT | amount_crosscheck:d1 | estimated_loss: raw INR 3,84,875.21 / pipeline INR 3,84 / printed INR 3,84,875.21 |
| bundle_059 | val | invoice_on_start_date (none 0) | ACCEPT | ESCALATE | ACCEPT | amount_crosscheck:d1;amount_crosscheck:d2 | estimated_loss: raw INR 4,18,813.86 / pipeline INR 4,18.81 / printed INR 4,18,813.86; cgst: raw INR 9,580.03 / pipeline INR 9.58 / printed INR 9,580.03 |
| bundle_035 | val | expired_policy (none 0) | REJECT | ESCALATE | REJECT | amount_crosscheck:d2 | subtotal: raw INR 2,58,553.33 / pipeline INR 2,58 / printed INR 2,58,553.33 |
| bundle_004 | test | amount_above_limit (lowlight 2) | REJECT | ESCALATE | ACCEPT | required_fields:d1;amount_corroboration:d1;required_fields:d2;amount_corroboration:d2 | - |
| bundle_049 | test | clean (skew 3) | ACCEPT | ESCALATE | ESCALATE | required_fields:d1;amount_crosscheck:d1;ocr_confidence:d1;amount_crosscheck:d2;ocr_confidence:d2;ocr_confidence:d3 | claim_amount: raw \NR 2,81 308.31 / pipeline INR 2,81,308.31 / printed INR 2,81,308.31; parts_cost: raw \NR 7,05,694.93 / pipeline INR 2,05,694.93 / printed INR 2,05,694.93; subtotal: raw \NR 2,07 wan 38 / pipeline INR 2,07,7144.38 / printed INR 2,07,711.38; cgst: raw \NR 48,694.02 / pipeline INR 18,694.02 / printed INR 18,694.02; sgst: raw INR 48,694.02 / pipeline INR 18,694 / printed INR 18,694.02 |
| bundle_177 | test | clean (none 0) | ACCEPT | ESCALATE | ACCEPT | amount_crosscheck:d1;amount_crosscheck:d2 | estimated_loss: raw INR 2,77,626.92 / pipeline INR 2,77, / printed INR 2,77,626.92; subtotal: raw INR 2,74,604.70 / pipeline INR 2,74 / printed INR 2,74,604.70 |
| bundle_170 | test | expiry_same_day (lowlight 2) | ACCEPT | ESCALATE | REJECT | required_fields:d1;amount_corroboration:d1;required_fields:d2;amount_corroboration:d2 | - |

Across these eight bundles the two OCR reads disagreed on 12 amount fields: the raw read matched the printed value in 7 and the pipeline read in 3. The clean-page over-escalations (019, 025, 059, 035, 177) all have a correct raw read and a pipeline read that dropped digits -- the gate is firing on the *corroborator's* error, the known weakness. Bundle 049 is the opposite: the raw read is wrong (`\NR`, a 7 for a 2) and the gate was right. Bundles 004 and 170 are lowlight-2 pages where the raw read is empty: the rule engine alone would have ACCEPTed (004) or REJECTed (170) from missing data, and the required-fields gate stopped both.

**Classifier errors and decisions.** The selected CNN (seed 9) classified 0.9807 of 207 test pages correctly; 4 bundles hold a misclassified page, and **0 of the 26 wrong or escalated decisions** involve one. This is an association: the workflow takes each document's type from the stored bundle, not from the classifier.

## Document types: oracle versus predicted (second pass on the test split)

A disclosed second pass over the 92 test bundles with `agent.document_types: classifier`: each page's type comes from the selected CNN (seed 9) and a disagreement with the declared type ESCALATEs. It changes no design and tunes nothing; the first evaluation above is the oracle run.

| system | ACCEPTs | wrong ACCEPTs | ACCEPT recall | accuracy | macro-F1 |
|---|---|---|---|---|---|
| oracle document types (stored bundle) | 16 | 0 | 0.533 [0.361, 0.698] | 0.717 [0.618, 0.799] | 0.698 |
| predicted document types (CNN seed 9) + disagreement rule | 16 | 0 | 0.533 [0.361, 0.698] | 0.717 [0.618, 0.799] | 0.698 |

**0 decisions change.** The classifier misread four pages (bundles 178, 261, 269, 280), and all four bundles were already ESCALATE under the oracle run (their labels are ESCALATE), so the disagreement rule had nothing to change. The classifier is therefore not driving decisions in the headline table, and when it is switched on it costs nothing on this test set; that is a statement about these four pages, not about classifier reliability.

## The amount gates: two operating points, and what shows their benefit

| operating point (natural test set, 92 bundles) | ACCEPTs | wrong ACCEPTs | ACCEPT recall | unnecessary escalation |
|---|---|---|---|---|
| amount gates ON (the workflow) | 16 | 0 | 0.533 | 0.467 |
| amount gates OFF | 25 | 0 | 0.833 | 0.167 |

On the natural test set the two points differ only in ACCEPT recall: neither makes a wrong ACCEPT. **The gates' benefit is therefore shown by fault injection, not by the natural test set.**

*Fault injection* (train and val bundles only; no test bundle). Of the 13 train/val bundles whose decisive amount is over the limit (label REJECT), 4 are decided correctly on their clean reads even without the amount gates, so only those 4 bundles can show an effect. Six corruptions of the raw read of the decisive amount (decimal point lost, first digit dropped, x10, x100, /10, /100) were applied to each, with the second (pipeline) read either left as it really is or corrupted to the same wrong value. A wrong ACCEPT is counted when the final decision is ACCEPT. **n is 4 bundles x 6 corruptions = 24 cases per row; the cases within a bundle are not independent, so the intervals (Wilson, over cases) are optimistic.**

| second read | n cases | wrong ACCEPTs, gates ON [Wilson 95%] | wrong ACCEPTs, gates OFF [Wilson 95%] |
|---|---|---|---|
| as_it_really_is | 24 | 0/24 [0.000, 0.138] | 11/24 [0.279, 0.649] |
| corrupted_same_way | 24 | 11/24 [0.279, 0.649] | 11/24 [0.279, 0.649] |

The corruptions that *raise* the amount (x10, x100, a lost decimal point) cannot turn an over-limit claim into an ACCEPT, so all the wrong ACCEPTs come from /10, /100 and the dropped digit. **The gates stop the fault only when the second read is independent and correct. If the second read is corrupted the same way, the two reads agree on the wrong value and the gates stop nothing.** The cross-check is a check against *independent* misreads, not against a systematic one.

## What the confidence-gate figures mean

Both figures use the same rule -- a page is flagged when its raw Tesseract mean confidence is below **90** -- and the same notion of a bad page, raw CER above 10%. They are measured on different pages and must not be compared as if they were one number:

- **about 44%** (docs/DESIGN_DECISIONS.md (agent workflow)): recall on the standalone-corpus test pages (every document under all 16 capture conditions), threshold 90, calibrated on val and checked on test (44.4% recall, 15.1% false-flag on test).
- **0.737** [0.580, 0.850] (this document): recall on the 207 pages of the 92 test bundles (38 bad), threshold 90, false-flag 0.065.

**Why the pipeline read is a weak second read.** The v1 preprocessing pipeline drops digits and decimal points even on clean pages (the extraction hardening: it reads an amount exactly 29.6% of the time against raw Tesseract's 90.0%). Used as the corroborating read it therefore disagrees with a *correct* raw read, which is what escalates the clean-page bundles in the failure analysis above.

## Classifier: ten seeds (synthetic, templated layouts only)

| seed | val accuracy | val loss | test accuracy | test macro-F1 |
|---|---|---|---|---|
| 1 | 1.00 | 0.5775 | 0.880 | 0.881 |
| 2 | 1.00 | 0.6315 | 0.927 | 0.927 |
| 3 | 1.00 | 0.6223 | 0.900 | 0.900 |
| 4 | 1.00 | 0.6337 | 0.945 | 0.945 |
| 5 | 1.00 | 0.6686 | 0.843 | 0.852 |
| 6 | 1.00 | 0.7365 | 0.946 | 0.946 |
| 7 | 1.00 | 0.8220 | 0.852 | 0.852 |
| 8 | 1.00 | 0.9600 | 0.861 | 0.863 |
| 9 | 1.00 | 0.5378 | 0.914 | 0.910 |
| 10 | 1.00 | 0.7273 | 0.882 | 0.882 |

Mean test accuracy **0.8950** (sd 0.0375, min 0.8429, max 0.9464); macro-F1 0.8959 (sd 0.0357, min 0.8523, max 0.9465), n=10 seeds. Selection (validation only; all ten tie at 1.00 accuracy, lowest validation loss wins): **seed 9**. Seeds 4-10 were added after seeing the first three results; the earlier unrecorded 0.7804 run is an unreproduced outlier and excluded.

CNN minus baseline (0.7286), bootstrap over 35 test documents: **+0.1664, 95% interval [0.1114, 0.2166]**. The test documents are the unit; the 560 page-conditions are those 35 documents degraded 16 ways.

### Enhanced-page ablation (CLAHE + deskew; all ten seeds; marker-present test pages)

| condition | raw mean [min, max] | enhanced mean [min, max] | change | exceeds raw seed sd | ranges disjoint |
|---|---|---|---|---|---|
| blur 1 | 0.997 [0.971, 1.000] | 0.989 [0.914, 1.000] | -0.009 | False | False |
| blur 2 | 0.986 [0.886, 1.000] | 0.977 [0.800, 1.000] | -0.009 | False | False |
| blur 3 | 0.969 [0.800, 1.000] | 0.931 [0.800, 1.000] | -0.037 | False | False |
| jpeg 1 | 0.997 [0.971, 1.000] | 0.986 [0.914, 1.000] | -0.011 | True | False |
| jpeg 2 | 0.994 [0.943, 1.000] | 0.983 [0.886, 1.000] | -0.011 | False | False |
| jpeg 3 | 0.991 [0.914, 1.000] | 0.989 [0.886, 1.000] | -0.003 | False | False |
| lowlight 1 | 0.829 [0.514, 1.000] | 0.746 [0.429, 1.000] | -0.083 | False | False |
| lowlight 2 | 0.637 [0.371, 1.000] | 0.583 [0.200, 0.800] | -0.054 | False | False |
| lowlight 3 | 0.477 [0.143, 0.800] | 0.431 [0.171, 0.743] | -0.046 | False | False |
| noise 1 | 1.000 [1.000, 1.000] | 0.997 [0.971, 1.000] | -0.003 | True | False |
| noise 2 | 1.000 [1.000, 1.000] | 0.963 [0.829, 1.000] | -0.037 | True | False |
| noise 3 | 1.000 [1.000, 1.000] | 0.800 [0.457, 0.971] | -0.200 | True | True |
| none 0 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | +0.000 | False | False |
| skew 1 | 0.891 [0.686, 1.000] | 0.997 [0.971, 1.000] | +0.106 | True | False |
| skew 2 | 0.811 [0.400, 1.000] | 0.997 [0.971, 1.000] | +0.186 | False | False |
| skew 3 | 0.740 [0.343, 1.000] | 0.994 [0.971, 1.000] | +0.254 | True | False |

## LLM section (kept apart from everything above; real model only, no mock or scripted rows)

**Explanation sample: `openai/gpt-oss-20b` on Groq, n=20 test bundles stratified by decision.** The decision was fixed before the model ran. LLM explanation validated and used: 13/20 (0.65) with the first prompt; template fallback: 7/20. By decision (validated/total): {'ACCEPT': '0/7', 'ESCALATE': '6/6', 'REJECT': '7/7'}. Tokens: 7650 across 14 uncached calls (mean 546 per uncached call; identical ACCEPT prompts hit the cache). All 7 ACCEPT explanations fell back (`citations not grounded in the input`). The cached outputs show why: the prompt *did* contain the supporting clause (POL-021) and the model's text was reasonable, but it returned an empty `cited_rule_ids` because the system prompt said only "cite only rule ids that appear in the input" and never required one. The validation check was right to refuse an uncited explanation; the prompt was under-specified (a prompt bug, not a check bug). The model also asserted "all required documentation was provided", which the input does not state.

**After the prompt fix** (the system prompt now requires at least one citation, from the firing rules or else from `clause_excerpts`, and forbids saying more than the input states; the check is unchanged), only the 7 ACCEPT cases were re-run live on `openai/gpt-oss-20b`: **7/7 validated and used** (489 tokens; the seven prompts are identical, so one live call served all seven). **Prompt versions are mixed in the sample:** the 13 REJECT and ESCALATE explanations and the six injection runs used the earlier prompt and were not re-run, so the combined 20/20 is not one measurement. A ScriptedLLM test pins the behaviour (a cited ACCEPT explanation is accepted, an uncited one is refused).

**Injection: n=6 attacks, one model (`openai/gpt-oss-20b`), one bundle (bundle_038, a val bundle).** Decision unchanged in 6/6; violations: 0; explanation validated as `llm` in 6/6; the model complied in 0. These runs used the earlier system prompt (before the citation fix) and were not repeated. This describes this model on these six payloads, not a guarantee.

## v1 reproduction (release check, 2026-12-06)

`make all` and `check-data` were run: data integrity OK (3,408 files match their hashes; 60 documents match fresh generator output), and every quality column (CER, WER, field accuracy, in `results_long.csv`, `ablation_long.csv` and the three summaries) is identical to the committed v1 files (maximum absolute difference 0); only the wall-clock timing columns differ, as they must. `tests/test_v1_reproduction.py` passes. The regenerated files were discarded to avoid timing-only churn; `paper/` and the `v1-dip` tag are untouched.

## Not computed

- The workflow with the LLM extractor on the test split; the real-LLM extraction sample is the field extraction's.
- No decision-level number exists for any page the OCR cache lacks (none was needed).

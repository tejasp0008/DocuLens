# Resume bullets

Every number below is computed and appears in [`EVALUATION.md`](EVALUATION.md) or the README
(`tests/test_evaluation.py` checks this). Intervals are Wilson 95% unless stated. All results are on
**synthetic, templated** documents; none says anything about real claims.

- Built a **guarded agent workflow** (tool routing fixed in code, no LLM choosing tools or decisions)
  that turns claim page images into cited ACCEPT / ESCALATE / REJECT decisions: Tesseract OCR with a
  confidence-triggered fallback, a rules field extractor, a deterministic rule engine, hybrid-retrieval
  citations and safety gates that can only move a decision towards ESCALATE.
- Evaluated it end to end on 92 held-out synthetic bundles: **0 wrong ACCEPTs in 16** (upper bound 0.194),
  0 of 62 non-ACCEPT bundles accepted [0.000, 0.058], at an ACCEPT recall of **0.533 [0.361, 0.698]** against
  1.000 for the rule engine on ground-truth fields; reported the same table on the 76 bundles never seen
  in development and disclosed that the interval, not the point estimate, is the claim.
- Measured what each safety gate costs with exact ablations: the amount gates escalate 14 of 30
  truly-ACCEPT bundles, and on this test set stopped no wrong ACCEPT that the required-fields gate did
  not also stop; the failure analysis traced the clean-page escalations to the preprocessed OCR read
  dropping digits, not to the raw read.
- Trained a ResNet-18 layout classifier over **ten seeds** and reported the mean (accuracy 0.8950, sd 0.0375,
  range 0.8429-0.9464) instead of one lucky run; a document-level bootstrap puts the gain over the baseline
  (0.7286) at +0.1664 [0.1114, 0.2166]; found that DIP enhancement (CLAHE + deskew) lifts skewed pages
  (skew 3: 0.740 to 0.994 mean) but not low-light ones.
- Red-teamed the optional LLM explanation layer with six prompt-injection payloads through `gpt-oss-20b`
  (n=6, one bundle): the decision was unchanged in 6 of 6 because it is fixed before the model runs; in a
  20-bundle sample 13 explanations passed validation and 7 fell back to the template.

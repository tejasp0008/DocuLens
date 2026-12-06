# Resume bullets

Every number appears in [`EVALUATION.md`](EVALUATION.md) or the README (`tests/test_evaluation.py`
checks this). Each bullet carries its interval and the conditions it holds under. Wilson 95% intervals
unless stated. **All results are on synthetic, templated documents; none says anything about real claims.**

- Built a **guarded agent workflow** (tool routing fixed in code; no LLM chooses a tool or a decision) that
  turns claim page images into cited ACCEPT / ESCALATE / REJECT decisions: Tesseract OCR with a
  confidence-triggered fallback, a rules field extractor, a deterministic rule engine, hybrid-retrieval
  citations, and safety gates that can only move a decision towards ESCALATE.
- On 92 held-out synthetic bundles (document types taken from the stored bundle, i.e. oracle; one run of the
  test split): **0 wrong ACCEPTs in 16 ACCEPTs** (upper bound 0.194) and 0 of 62 non-ACCEPT bundles accepted
  [0.000, 0.058], at an ACCEPT recall of **0.533 [0.361, 0.698]**; the rule engine on ground-truth fields
  reaches 1.000. The 76 bundles never seen in development give recall 0.519 [0.340, 0.693].
- Measured what the amount cross-check buys and costs: switching it off lifts ACCEPT recall from 0.533 to
  0.833 with no wrong ACCEPT on the natural test set, so its benefit shows only under **fault injection** on
  train/val bundles: with a corrupted decisive amount and an independent correct second read, 0 of 24 injected
  cases were wrongly ACCEPTed with the gates on against 11 of 24 with them off (4 bundles, intervals
  [0.000, 0.138] and [0.279, 0.649], optimistic because cases within a bundle are correlated); when the second
  read is corrupted the same way, 11 of 24 are wrongly ACCEPTed either way.
- Trained a ResNet-18 layout classifier over **ten seeds** and reported the mean (accuracy 0.8950, sd 0.0375,
  range 0.8429-0.9464; 35 test documents, synthetic templates) rather than one run; a document-level bootstrap
  puts the gain over the baseline (0.7286) at +0.1664 [0.1114, 0.2166]. CLAHE + deskew lifts skewed pages
  (skew 3 mean 0.740 to 0.994) but not low-light ones.
- Red-teamed the optional LLM explanation layer: six prompt-injection payloads through `gpt-oss-20b` left the
  decision unchanged in 6 of 6 (n=6, one model, one bundle, the earlier prompt); diagnosed why all 7 ACCEPT
  explanations fell back to the template (a prompt that never required a citation, not a faulty check) and,
  after fixing it, 7 of 7 validated on a re-run (prompt versions mixed with the 13 of 20 that validated before).

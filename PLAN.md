# DocuLens v2 plan

Agentic document intake for Indian insurance and KYC workflows: DIP + learned
vision + RAG + MCP + agent, built on the v1 classical pipeline.

Read [CLAUDE.md](CLAUDE.md) before starting any session. **One session at a
time**: do only the current session, tick its boxes, append to *Decisions and
notes*, commit, stop.

- v1 is frozen at tag `v1-dip` (commit `c74abe8`) on `main`. v2 work happens on
  `v2-agent`.
- `make all` must keep reproducing the v1 numbers in `results/`. Treat any diff
  there as a regression, not a result.

---

## Session 0 — Setup

- [x] v1 read, `make test` green (124 passed), `make lint` green (ruff check + format)
- [x] Tag `v1-dip` created on the v1 commit; branch `v2-agent` created from it
- [x] `CLAUDE.md` written with the standing rules for every future session
- [x] `PLAN.md` written with session checklists and this notes section
- [x] Optional extras `ml`, `agent`, `demo` declared in `pyproject.toml`; core install unchanged

## Session 1 — Data and corpus

- [x] Synthetic Indian KYC and claim document types generated with exact ground-truth JSON, seeded from 42; synthetic only, never real Aadhaar or PAN images
- [x] A policy-wording corpus with stable chunk ids and a citable `source` for every passage
- [x] A labelled set of claim scenarios: expected decision (ACCEPT / ESCALATE / REJECT) and the rule each decision must cite
- [x] Train/val/test split fixed and recorded before any tuning; each bundle in exactly one split, every scenario present in all three
- [x] Tests cover generation determinism and manifest schema, offline; v1 reproduction verified

## Session 1b — Data hardening

- [x] Bundle count configurable, default 300, scenarios equally represented and all three splits populated per scenario
- [x] ACCEPT held between 25% and 40% of the corpus, asserted by a test
- [x] Multi-rule scenarios labelled with every firing rule id and the deciding subset; precedence pinned by tests and documented in `configs/rules.yaml`
- [x] SHA-256 manifest of generated data, `check-data` wired into `make all`, fast tests that fail with an actionable message
- [x] Identity layouts carry a visible SPECIMEN mark that is also in the ground truth, so CER is undistorted

## Session 2 — LLM layer

- [x] `LLMClient` Protocol with a config-selected implementation; `MockLLM` is the default in tests *and* the shipped default provider
- [x] Pydantic models for request and response; structured output validated, with exactly one corrective retry then `LLMValidationError`
- [x] API keys read only from environment variables (`.env` loaded at startup, shell wins); `.env` gitignored; the suite passes with no key and no network
- [x] Model id, token counts, latency, cache status and attempts recorded on every call and aggregated per run
- [x] Prompt templates versioned in `prompts/` as `<name>.v<n>.md`, loaded with an explicit version
- [x] Free-tier protection in the client: rolling-window RPM/TPM limiter, persisted daily budget with a hard stop, backoff with jitter honouring `Retry-After`, on-disk cache where a hit costs no budget
- [x] Prompt-injection helper fencing untrusted text, with tests including a forged-delimiter case
- [x] `doculens llm-check`, verified live against Groq

### Session 2 follow-ups

Confirmed on 2026-12-02 (read-only checks, no code changed):

- [x] **Budget JSON and cache are gitignored.** `git check-ignore` confirms both
  `outputs/llm_budget.json` and `outputs/llm_cache/**` are ignored by the
  existing `outputs/*` rule. Neither has ever been staged.
- [x] **The API key is not in cache files today.** The stored payload is
  `{text, provider, model, prompt_tokens, completion_tokens, finish_reason,
  version}` — request headers are never persisted, and the key appears only in
  the `authorization` header, which is not part of the cache entry or the cache
  key. Checked against the 4 entries currently on disk: 0 contain the key.
- [x] **429 backoff and validation retry-then-fail are covered**, in
  `tests/test_llm_client.py`:
  - 429/5xx: `test_a_429_is_retried_and_then_succeeds`,
    `test_retries_are_exhausted_and_then_raise`,
    `test_retry_after_is_honoured_over_the_backoff_curve`,
    `test_groq_style_reset_headers_are_understood`,
    `test_backoff_grows_exponentially_without_a_server_hint`,
    `test_a_client_error_is_not_retried` (401 is *not* retried).
  - Validation: `test_invalid_structured_output_is_retried_once_then_succeeds`,
    `test_invalid_structured_output_twice_raises` (asserts exactly two provider
    requests, so the retry cannot become a loop),
    `test_schema_violating_but_valid_json_also_retries` (syntactically valid
    JSON that breaks a field constraint).

Closed in Session 2b (2026-12-02):

- [x] **Regression test that the API key never reaches disk or a log.**
  `tests/test_llm_key_leak.py`, 11 tests. A sentinel key goes through the real
  clients with a recording transport, then everything they touched is swept:
  cache file contents, cache file *names*, the cache key itself, the budget
  JSON, and captured log output at DEBUG. Covers both providers, since they use
  different header names. Two guards keep it from passing vacuously: one test
  asserts the key *is* reaching the transport (so the others are not passing
  because authentication silently broke), and one plants the sentinel in the
  cache directory by hand to prove the sweep would catch a real leak. The
  genuine `UrllibTransport` logging path is exercised against the local discard
  port, so the real masking code runs without traffic leaving the machine.
- [x] **Structured-output mode for `openai/gpt-oss-20b` — measured, not
  assumed.** See the Session 2b decision note below for the numbers.

## Session 3a — OCR (done)

- [x] `OCREngine` widened with `read_detailed(img, include_words=True) -> OCRResult` carrying text, mean confidence, and per-entry boxes with confidence; `read` is a thin wrapper and every v1 caller and test still works
- [x] Tesseract confidence filled from `image_to_data`; v1 CER verified unchanged to 1e-9
- [x] Second engine registered in config and selected through `ocr/registry.py`: **PaddleOCR**
- [x] Both engines compared raw and preprocessed, in the same long format, on the test split, with CER, WER, per-field accuracy and runtime, every row labelled with engine and version
- [x] `docs/EXTENDING.md` §2 and §7 updated; §7's "word-level confidences and geometry" item closed
- [x] CLI `eval-ocr`, `make eval-ocr`; new tests for the interface and the harness

## Session 3c — Pin the generator clock

Closes the wall-clock defect recorded under *DEFECT FOUND AND FIXED* below.

- [x] `data.reference_date` in config, threaded through `DataConfig`, with
      every Faker relative offset resolved against it by `resolve_relative`
- [x] Pinned to **2026-11-10**, the only date in a 66-day scan that reproduces
      the submitted v1 dataset: 75/75 degraded images byte-identical by
      SHA-256, 1440/1440 committed v1 CER/WER rows to 1e-9
- [x] `tests/test_generator_clock.py` freezes the real clock a year apart and
      asserts byte-identical output, with a guard test so it cannot pass
      vacuously and a source check that no layout asks Faker for `"today"`
- [x] No v1 number recomputed and the `v1-dip` tag untouched; pinning restored
      v1 rather than replacing it
- [x] Regenerated `data/` so the on-disk corpus matches the pin, re-recorded
      hashes, and made the v1 CER reproduction a permanent test
      (`tests/test_v1_reproduction.py`)
- [x] `check-data`'s generator probe widened from 5 documents to all 60, and
      its per-document index derived from the doc id instead of a row's
      position in a sliced manifest
- [x] `docs/MODEL_CARD.md` corrected and held by `tests/test_model_card.py`,
      after 8 of its 16 per-condition cells were found never to have matched
      the results file
- [ ] Retrain the CNN classifier, which is still the artefact fitted to the
      superseded corpus; evaluated numbers moved by 0.0018, so this is a
      provenance debt rather than a metrics one (see `results/STALE.md`).
      **Blocked**: `train-classifier --model cnn` was refused by the sandbox
      permission layer, and it should not run while `eval-ocr` holds the CPU
      anyway, since it would contaminate the OCR runtime columns

## Session 3a-fix — `eval-ocr` made runnable and the full comparison landed

Session 3a shipped `eval-ocr` and committed with the comparison run still
executing. This session closes that: it makes a 1152-call job survivable and
then reports the numbers it produced.

- [x] The abandoned 6-document run renamed `results/ocr_long__subset_6docs.csv`
      and `results/ocr_summary__subset_6docs.csv`, so a 6-document subset can
      never be read as the full comparison. Kept, not deleted.
- [x] `eval-ocr --probe N` times N full-size images per method and prints
      seconds per call, CPU seconds, cores used and peak RSS; the expected
      total is projected from the **real** call count (images × methods) and
      printed before the job is started. No image is resized to go faster.
- [x] Resumable: every completed call appended to a checkpoint under
      `outputs/ocr_eval/` and skipped on restart; progress bar counting OCR
      calls with an ETA; per-call `--timeout`; `--limit` and `--conditions`
      flags; `--label` for subset runs; an INFO log line per call naming
      engine, version, method and image.
- [x] Same images, same split, same `read_detailed(include_words=True)` call
      for every engine; engine name and version on every row, and in the
      resume key, so an engine upgrade re-runs its rows.
- [x] Tesseract rows checked against committed v1 cell for cell by
      `compare_with_v1`, printed on every run. **All 576 cells now reproduce
      v1 exactly** — max absolute difference `0.0e+00`, bit for bit, on both
      `tesseract_raw` vs `baseline_raw` and `tesseract_pipeline_full` vs
      `pipeline_full`. The earlier mismatch was corpus drift, not this
      harness, and pinning `reference_date` removed it.
- [x] Mean OCR confidence reported per degradation and severity, with a
      Spearman check of whether confidence tracks CER. It does not, and that is
      stated plainly, because the Session 7 escalation rule depends on it.
- [x] 66 new tests (542 total), offline, no network, no API key.
- [x] **Transcripts stored and `--rescore` added**, after the reference-text
      correction cost 247 completed calls that could not be re-scored. Raw text
      and mean confidence go to a JSONL keyed by
      `(doc_id, degradation, level, method, engine)`; the metrics CSV schema is
      unchanged. `--rescore` recomputes CER, WER and field accuracy against the
      current references with no engine constructed, rewrites the checkpoint,
      and reports how many cells moved. Rescore and resume compose, which is
      the property that makes an hour of OCR survive a ground-truth fix.
      Timings are carried over, never recomputed: a rescore does no OCR, so
      reporting a runtime for it would be a fabricated number.

### The comparison, as run — 1152 calls, 2026-12-05

`eval-ocr --no-resume`, 4 methods x 18 test-split documents x 16 conditions,
full page size, nothing resized, 0 timeouts and 0 errors. Quality columns are
deterministic; the cost column is **not** a benchmark (see the timing note).

| method | engine | version | CER | WER | field acc | conf |
| --- | --- | --- | --- | --- | --- | --- |
| `tesseract_pipeline_full` | tesseract | 5.5.4 | **0.0089** | 0.0898 | 0.7672 | 93.0 |
| `tesseract_raw` | tesseract | 5.5.4 | 0.0749 | 0.1082 | **0.8790** | 92.4 |
| `paddleocr_raw` | paddleocr | 2.10.0 | 0.1704 | 0.2695 | 0.8480 | 98.5 |
| `paddleocr_pipeline_full` | paddleocr | 2.10.0 | 0.2259 | 0.3068 | 0.7480 | 97.6 |

**PaddleOCR loses to Tesseract on this corpus, by a lot, and preprocessing
makes it worse.** The DIP pipeline was tuned for Tesseract in v1; applying it
to PaddleOCR costs 5.5 CER points. An engine swap is not a drop-in here, which
is the answer Session 3a was asked for.

**Confidence does not track CER for three of four methods.** Ranges across the
16 conditions, with Spearman rho over condition cells:

| method | conf range | rho | verdict |
| --- | --- | --- | --- |
| `tesseract_raw` | 79.9 - 94.9 (15.0) | -0.86 | tracks CER |
| `tesseract_pipeline_full` | 87.9 - 93.8 (6.0) | -0.09 | moves, does not track |
| `paddleocr_pipeline_full` | 95.2 - 98.3 (3.2) | -0.62 | flat |
| `paddleocr_raw` | 96.9 - 99.6 (2.6) | -0.48 | flat |

Stated plainly for Session 7: **a confidence threshold alone cannot drive the
"unreadable document" ESCALATE rule.** Only raw Tesseract has both the range
and the correlation to support one. On `pipeline_full` -- the configured
headline method -- confidence spans 6 points with rho -0.09, so a threshold
there would fire essentially at random with respect to actual error. The
escalation rule needs a second signal.

### FOUND: the DIP pipeline eats decimal points, and CER hid it

The field-accuracy column added this session is what surfaced this; v1's
CER-only evaluation ran 1440 calls over this corpus and never saw it.

On a clean page, `tesseract_pipeline_full` reads `20,248.89` as
`20,248 89`, `97,711.48` as `97,711 48`, and `CLM/2025/6609140` as
`CLM/2025/6609 140`. Corpus-wide, over 1104 ground-truth decimal amounts:

| token class | n | `tesseract_raw` | `tesseract_pipeline_full` |
| --- | --- | --- | --- |
| decimal amounts (`20,248.89`) | 1104 | **92.0%** | **32.5%** |
| sentence periods (`CO. LTD.`) | 432 | 94.0% | 60.4% |
| slashes in ids (`CLM/2025/...`) | 464 | 83.4% | 86.6% |

The damage is specific to small isolated dot-shaped glyphs -- slashes are
unaffected, and are marginally *better* under the pipeline -- which points at
the morphological step as the cause. PaddleOCR shows the same pattern
(79.3% raw -> 21.4% pipelined), so it is the pipeline, not the engine.

**Why CER did not catch it.** One lost character in eight moves CER by about
0.001. The same loss turns a claim amount into a number 100x too large. CER
weights every character equally; a claim stands or falls on a handful of
identifiers. This is the concrete argument for field accuracy being reported
alongside CER rather than instead of it.

**Consequences, none of them acted on in this session:**

- The v1 headline "mean CER drops 88%" is arithmetically true and reproduces
  exactly, but it is carried by 2 of 16 conditions. On **11 of 16** raw
  Tesseract has the *lower* CER; the pipeline is ahead on only 5, and almost
  all of its margin comes from `lowlight` 2 and 3, where raw collapses
  (CER 0.5255 and 0.5805) and the pipeline holds at 0.0087. Its other three
  wins are worth -0.0277, -0.0055 and -0.0370 CER. Outside the two lowlight
  cells the pipeline is a net loss.
- Mean field accuracy is **11.2 points worse** with the pipeline than without
  (0.7672 vs 0.8790), and worse on **13 of 16** conditions. The 3 where it
  helps are exactly the cells where raw collapses: `lowlight` 3, `skew` 2 and
  `skew` 3.
- So the right default is conditional, not fixed: detect the lowlight-style
  failure and preprocess only then. That is a Session 4/7 decision and is
  recorded here, not implemented.
- **v1 is not touched.** Fixing the morphology would change every v1 number,
  which `make all` must keep reproducing. This is a finding against the
  pipeline, logged for the agent sessions to act on.

## Session 3b — Classifier (done)

- [x] `DocumentClassifier` Protocol with two implementations selected by `classifier.model`
- [x] Baseline: 33 layout statistics into scikit-learn logistic regression
- [x] Improved: timm ResNet-18 fine-tuned on CPU/MPS, seeded, degradations as augmentation
- [x] Test-split metrics: accuracy, macro-F1, confusion matrix, accuracy per degradation and severity
- [x] SPECIMEN marker ablation, present vs masked, both numbers reported
- [x] `docs/MODEL_CARD.md` with the data, the metrics, the marker gap and the "synthetic, templated layouts" statement
- [x] CLI `train-classifier` / `eval-classifier`, `make classifier`, 36 new tests

## Session 3 — Learned vision (classifier; superseded by 3b)

- [ ] Document classifier behind a Protocol, chosen by config; trained on train, selected on val, reported on test only
- [ ] A trivial baseline (majority class) reported beside it, so the gain is attributable
- [ ] Heavy dependencies live in the `ml` extra; the core install is unaffected and tests skip cleanly when it is absent
- [ ] Per-type pipeline routing driven by config, not by a code branch
- [ ] `OCREngine` widened with `read_detailed(img) -> OCRResult` carrying the text, the mean confidence, and per-word boxes with per-word confidence; `read(img) -> str` kept as a thin wrapper over it so every v1 caller and test is unchanged
- [ ] **Report classifier results as "synthetic, templated layouts", never as document classification accuracy.** Every page comes from one of five fixed templates with the same font, margins and field order, so the task is closer to template matching than to reading real documents. A number quoted without that qualifier will be read as a claim about scanned paper, which it is not evidence for.
- [ ] **State in the model card that the identity layouts carry a marker line that could act as a shortcut feature.** `SPECIMEN_MARK` appears on exactly `pan_card` and `driving_licence` and on no other layout, so a classifier can separate those two classes from that one line alone and never learn anything about identity documents. Measure it rather than assume: report accuracy with the marker line present and with it masked or removed, and if the gap is large, say so in the card instead of quoting the higher number.

## Session 4 — Field extraction (done)

Runs entirely on the transcripts `eval-ocr` stored, so **no OCR is re-run**.
`eval-extraction` reads `outputs/ocr_eval/*.transcripts.jsonl`.

- [x] `FieldExtractor` Protocol with Pydantic models throughout:
      `ExtractionRequest`, `ExtractionResult`, `ExtractedField`, `TextSpan`.
      Two implementations chosen by `extraction.extractor`: `rules` and `llm`.
- [x] Per-document-type schemas built from the generator's JSON, keys pinned
      and `extra="forbid"`, with a one-line `description` on each of the 26
      claim-form and 24 invoice fields. `check_against_truth` fails loudly if
      the declared keys ever drift from the corpus.
- [x] Field-level precision, recall and F1 written long-format, per document
      type, per degradation level and per OCR source.
- [x] Missing and low-confidence fields represented explicitly: every known
      key appears in every result, `value=None` where nothing was found.
- [x] **`reasoning_effort` plumbed through `llm.*` and set `low`.**
- [x] **Tokens per call measured, not estimated** (see below).
- [x] **`json_schema` mode made usable** by post-processing the schema. It now
      returns 200 and validates. The Session 2b attribution was wrong and is
      corrected below.
- [x] **Field names fixed with a `description` each**, and the effect measured
      before and after rather than assumed.
- [x] **`ScriptedLLM` added** with `correct`, `hallucinated`,
      `injection_compliant`, `invalid_schema` and `empty` scenarios.
- [x] **No quality metric from `MockLLM`.** `eval-extraction` prints a notice
      and reports nothing when the provider is `mock`.
- [x] **Full test set uses the rules extractor**; the LLM runs on a labelled
      sample beside it.
- [x] **`gpt-oss-20b` vs `gpt-oss-120b` screened on 10 extractions each.**
- [x] CLI `eval-extraction`; 67 new tests (614 total), offline, no key.

### Measured token cost — 2026-12-05

Two real calls to `openai/gpt-oss-20b`, `reasoning_effort: low`,
`structured_mode: json_schema`, one invoice (24 fields) and one claim form
(26 fields):

| | tokens |
| --- | --- |
| prompt | 2008 |
| completion | 410 |
| **total per call** | **2418** |

So the 30-call sample costs **72,555 tokens, 36.3%** of the 200,000-token
daily ceiling, and the binding constraint is the per-minute ceiling:
8,000 tokens/min / 2,418 = **3.3 calls/min**, i.e. at least 9 minutes.

`extraction.llm.max_tokens: 2048` exists because of this work. At
`llm.max_tokens` (512) a 26-field claim form overruns and the provider
returns a flat `HTTP 400: Failed to generate JSON` — not a length error —
which is expensive to diagnose from the outside.

### CORRECTION: why `json_schema` was returning 400

Session 2b recorded the cause as a missing `additionalProperties: false`.
**That was wrong**, and a control call settles it. Pydantic *does* emit
`additionalProperties: false` whenever the model sets `extra="forbid"`, which
these schemas do. What it omits is `required`: every extraction field defaults
to `None`, so `required` is absent altogether. Sending that exact schema:

```
400: invalid JSON schema for response_format: 'InvoiceFields':
     /required: `required` is required to be ...
```

`required` was the blocker. `strict_schema` sets both anyway, because
`additionalProperties` is genuinely absent from nested `$defs` built from
models that do not forbid extras. Pinned by a test that asserts pydantic
supplies one clause and omits the other.

Forcing every key into `required` would normally force the model to invent a
value for every field it cannot find. It does not here, because optionality
lives in the *type* (`str | None` → `anyOf: [string, null]`) rather than in
`required`, so "not on the page" stays expressible as `null`.

### Rules extractor — test split, 2026-12-05 — DEVELOPMENT NUMBERS

**These are development numbers, not held-out ones.** The rules were written
and debugged while scoring these same 18 test documents: three bugs were found
and fixed against them (`_SECTION` swallowing uppercase values, a stray `.`
beating the real value, two fields claiming one line). A number measured on
the data used to debug is optimistic by an unknown amount, so it is labelled
everywhere it appears. The held-out figure is in Session 4b.

1152 transcripts, 18 documents x 16 conditions x 4 OCR sources,
**28,544 field decisions**. Deterministic, free, no key.

| OCR source | precision | recall | F1 (development) | hallucination |
| --- | --- | --- | --- | --- |
| `tesseract_raw` | 0.9155 | 0.7990 | **0.8533** | 0.0 |
| `tesseract_pipeline_full` | 0.7626 | 0.7581 | 0.7604 | 0.0 |
| `paddleocr_raw` | 0.7100 | 0.6502 | 0.6788 | 0.0 |
| `paddleocr_pipeline_full` | 0.6709 | 0.6173 | 0.6430 | 0.0 |

By type: `claim_form` F1 0.7873, `invoice` F1 0.6960. Easiest conditions are
clean (0.8500) and `blur` 1 (0.8499); hardest are `skew` 3 (0.4772) and
`skew` 2 (0.6310).

**The 0.0 hallucination rate is true by construction, not by merit.** A rules
extractor can only copy substrings of the transcript, so every value it
reports is grounded. It is asserted in a test so the figure means something.

### LLM extractor — sample of 30, `openai/gpt-oss-20b`, 2026-12-05

**A SAMPLE, NOT THE TEST SET.** 30 transcripts, 13 documents, all 16
conditions, all 4 OCR sources, drawn by a deterministic stratified sampler
(seed 42). 750 field decisions. `schema_mode: strict`,
`structured_mode: json_schema`, `reasoning_effort: low`.

| OCR source | n fields | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| `tesseract_raw` | 198 | 0.8333 | 0.8333 | **0.8333** |
| `paddleocr_raw` | 176 | 0.7886 | 0.7841 | 0.7863 |
| `tesseract_pipeline_full` | 200 | 0.7500 | 0.7500 | 0.7500 |
| `paddleocr_pipeline_full` | 176 | 0.7399 | 0.7273 | 0.7335 |

**Hallucination rate 0.0: zero of 746 answered values were absent from the
transcript.** Grounding is decided by searching the real transcript, never by
asking the model where it looked.

**Paired comparison, identical 30 transcripts** — the only fair one, since the
rules table above covers 1152:

| extractor | precision | recall | F1 |
| --- | --- | --- | --- |
| `rules` | 0.7271 | 0.6787 | 0.7021 |
| `llm` (gpt-oss-20b) | 0.7788 | 0.7747 | **0.7767** |

The LLM is **+0.075 F1** overall, and its margin is largest exactly where the
rules extractor is weakest: `paddleocr_raw` +0.167, where PaddleOCR detaches
values onto their own lines and sometimes sorts them above their label.

### Model screening — 10 extractions each

| model | schema-valid | fields exact | tokens/call |
| --- | --- | --- | --- |
| `openai/gpt-oss-20b` | 10/10 | 247/248 | 2458 |
| `openai/gpt-oss-120b` | 10/10 | 247/248 | 2519 |

**Screening only, n=10 per model.** Neither can be rejected and the two
cannot be separated: identical field accuracy, zero validation failures.
`20b` is kept because it is cheaper per call. Exactly the outcome PLAN.md
anticipated — enough to reject a model that fails often, not enough to
separate two that rarely do.

### Constraining the field keys: measured, and it matters

PLAN.md asked for per-field accuracy before and after. Running it exposed a
confound worth recording: the prompt lists every key *and* the schema enforces
them, so "strict vs loose schema" alone changes nothing — the model is already
being told the names. Three arms were needed.

| arm | n calls | invented keys | F1 |
| --- | --- | --- | --- |
| prompt does **not** name the keys, loose schema | 5 | 24 of 47 distinct | **0.3344** |
| prompt names the keys, loose schema | 10 | 0 | 0.7720 |
| prompt names the keys, strict schema | 10 (paired) | 0 | 0.7720 |

Without the key list the model names fields after the printed labels:
`date_of_intimation` for `claim_date`, `policyholder_name` for `insured_name`,
`amount_claimed` for `claim_amount`, `email_address` for `email`, `pin_code`
for `pincode`, `registration_number` for `vehicle_registration`,
`cgst_9_percent` for `cgst`. **63 of 126 answered field rows carried a key
nothing downstream can match** — the Session 2b observation, reproduced and
quantified.

So: **the prompt's field list is doing the work, and the schema is what turns
a tendency into a guarantee.** Keep both. The schema alone is not what buys
the accuracy, and saying otherwise would misattribute a 0.44 F1 difference.

The withheld-names arm also destabilised the output *shape*: with provider
enforcement on, the model returned a bare JSON array instead of the object and
Groq rejected it outright. That failure is what prompted making the
evaluation loop tolerant — one document's rejection is now scored as a
document that answered nothing, with a warning, instead of discarding the
other 29.

### FOUND: extracted amounts are wrong by orders of magnitude under the pipeline

Session 3a-fix found the DIP pipeline erasing decimal points. This session
shows what that does to the values a claims system would actually act on.
Over every answered amount field (`labour_charges`, `parts_cost`, `subtotal`,
`cgst`, `sgst`, `total_amount`, `claim_amount`, `estimated_loss`), parsed to
numbers and compared with the printed figure:

| OCR source | n | exact | within 1% | **off by >10x** | median ratio |
| --- | --- | --- | --- | --- | --- |
| `tesseract_raw` | 1117 | 90.0% | 93.4% | 2.4% | 1.0000 |
| `tesseract_pipeline_full` | 1280 | 29.6% | 93.8% | 5.8% | 1.0000 |
| `paddleocr_raw` | 1074 | 49.7% | 71.6% | 21.8% | 1.0000 |
| `paddleocr_pipeline_full` | 1125 | 15.9% | 38.2% | **59.1%** | **0.0010** |

Two different failures:

- **Tesseract + pipeline loses the paise.** `INR 20,248.89` is read as
  `INR 20,248` — 91.6% of its wrong amounts are a truncated prefix. Exactness
  collapses (90.0% → 29.6%) but magnitude survives (93.8% within 1%).
- **PaddleOCR + pipeline loses the magnitude.** `INR 20,248.89` becomes
  `INR 77.46` — a median ratio of **0.0010**, a thousandfold error, and some
  values are taken from a different line entirely (`77.46` is the first digits
  of `77,462.59`). **59.1% are off by more than 10x.** These amounts are not
  usable for any decision.

Amount fields are the weakest in the whole table, and the gap tracks the
pipeline rather than the extractor: on `tesseract_raw` amounts score 0.7852
against 0.8021 for everything else, a gap of 0.017; on
`tesseract_pipeline_full` it is 0.2961 against 0.8591, a gap of 0.563.

**Consequence for Session 7, recorded not implemented:** a claim whose amount
came through `pipeline_full` cannot be auto-ACCEPTed on that amount. The
cheapest correct fix is to read amount fields from the raw transcript even
when the pipeline is used for everything else, which the stored transcripts
already make possible at no OCR cost.

### Session 4 decisions

- **Spans are located by code, never reported by the extractor.** A model
  asked to cite its evidence will cite evidence for values it invented, so a
  self-reported span is worthless exactly when it matters. `find_span`
  searches the transcript; a value with no span is not in the OCR text, and
  that is the hallucination metric.
- **The span check does not forgive a lost decimal point.** It ignores
  whitespace and case and nothing else. A check loose enough to accept
  `20,248 89` as evidence for `20,248.89` would certify the one error this
  corpus is most prone to.
- **Precision over zero answers is 0.0, not 1.0.** "It was never wrong"
  would rank a silent extractor as perfect.
- **An invented key is scored as answered-and-wrong**, never skipped, so a
  loose extractor cannot raise its precision by renaming fields.
- **A failed extraction is scored as a document that answered nothing**, with
  a warning, rather than aborting the run or being dropped from the
  denominator.
- Default `extraction.ocr_source` is `tesseract_pipeline_full` to match v1's
  headline method, but the table above shows `tesseract_raw` is the better
  input for extraction. Left as the default deliberately; changing it is a
  Session 7 decision about which transcript each field should come from.

## Session 4b — Extraction hardening

Hardening only: no Groq budget was spent, and Session 5 was not started.
Everything here reads transcripts already on disk or produces new ones with
the existing resumable harness.

- [x] Session 4 confirmed committed at `d46ab07`, clean tree, 619 tests, ruff clean.
- [x] The Session 3a-fix outputs printed in full: comparison table with CER,
      WER, field accuracy and runtimes; confidence per degradation and
      severity; confidence-against-CER correlation stated plainly.
- [x] Tesseract timed alone in a fresh process with no PaddleOCR loaded, next
      to the in-run figure. **This resolved the open timing question** and
      corrected a methodological error of mine.
- [x] Rules frozen at `d46ab07` **before** val was transcribed, verified
      byte-identical afterwards; val split OCR'd (384 calls) and scored once.
      Test numbers relabelled **development** in PLAN.md and the README.
- [x] Schemas and rules for `repair_estimate`, `pan_card` and
      `driving_licence`, with a drift check that reaches all five layouts by
      going to the generator rather than to disk.
- [x] Bundle pages OCR'd (414 calls) and scored: 9,522 field decisions over
      four layouts. `repair_estimate` has no supervision anywhere and is
      reported as unscored.
- [x] Amount reliability across every dataset and OCR source; two Session 7
      ESCALATE notes added.
- [x] Structured-output mode recorded per experiment arm; the 30-transcript
      sample's exact composition recorded; the hallucination metric's blind
      spot quantified.
- [x] 46 new tests (665 total), offline, no network, no API key.


### HELD-OUT CHECK: the rules extractor on the val split

**Why this exists.** The rules were written and debugged against the 18 test
documents, and three bugs were found and fixed against them. A number measured
on the data used for debugging is optimistic by an unknown amount, so 0.8533
is a *development* figure and is labelled as such everywhere.

Procedure, in this order: the rules were frozen and committed (`d46ab07`)
**before** any val page was OCR'd; the val split was then transcribed with the
existing resumable harness (`eval-ocr --split val --engines tesseract`, 384
calls, 12 documents x 16 conditions x 2 methods); extraction was scored once.
**No rule was edited after seeing val.** Verified mechanically rather than
asserted: `CLAIM_FORM_RULES`, `INVOICE_RULES` and every shared function on the
extraction path (`label_token`, `_strip_label_suffix`, `split_lines`,
`_known_labels`, `_is_value_line`, `_neighbour_values`, `_value_from`,
`RulesExtractor`) are byte-identical to the frozen commit.

PaddleOCR was left out: adding `paddleocr_raw` to the val run projected at
about 24 further minutes on top, and the comparison it would support is
already made on the test split.

| OCR source | n fields | precision | recall | **F1 (held out)** | F1 (development) |
| --- | --- | --- | --- | --- | --- |
| `tesseract_raw` | 4864 | 0.9239 | 0.8061 | **0.8610** | 0.8533 |
| `tesseract_pipeline_full` | 4864 | 0.8088 | 0.8037 | **0.8062** | 0.7604 |

**The held-out figure is higher, and that is composition, not generalisation.**
The val split is 68.4% claim-form fields against the test split's 40.8%, and
claim forms are the easier layout. Controlling for document type is the
comparison that means anything:

| doc type | OCR source | development | held out | delta |
| --- | --- | --- | --- | --- |
| `claim_form` | `tesseract_raw` | 0.8590 | 0.8645 | **+0.0055** |
| `claim_form` | `tesseract_pipeline_full` | 0.8496 | 0.8510 | **+0.0014** |
| `invoice` | `tesseract_raw` | 0.8494 | 0.8534 | **+0.0040** |
| `invoice` | `tesseract_pipeline_full` | 0.6990 | 0.7093 | **+0.0103** |

Every cell is within +0.011, and all four move *up*. **The rules do not
overfit the test split**, which is the question this check was asked to
answer. The honest reading of the headline pair is that 0.8533 and 0.8610 are
the same number measured on two different document mixes, and the per-type
figures are the ones to quote.

**No bug was exposed, so the session continued.** Val did reproduce the
test-split failure mode exactly, now on unseen data:

| condition | `tesseract_raw` | `tesseract_pipeline_full` |
| --- | --- | --- |
| `none` 0 | 0.9967 | 0.7993 |
| `blur` 3 | 1.0000 | 0.5092 |
| `lowlight` 2 | **0.0000** | 0.7895 |
| `lowlight` 3 | **0.0000** | 0.7928 |
| `skew` 3 | 0.4185 | 0.8325 |

Raw Tesseract is near-perfect on twelve of sixteen conditions and **collapses
to zero on `lowlight` 2 and 3**, where the pipeline holds at 0.79. That is the
whole case for preprocessing, and the whole case against applying it
everywhere: outside those cells the pipeline costs 0.15 to 0.49 F1.

Held-out amount reliability, same shape as the test split:

| OCR source | n | exact | within 1% | off by >10x |
| --- | --- | --- | --- | --- |
| `tesseract_raw` | 558 | 0.8835 | 0.9158 | 0.0197 |
| `tesseract_pipeline_full` | 640 | 0.3047 | 0.9359 | 0.0594 |

### Three more layouts have schemas; one of them has no documents to score

`repair_estimate`, `pan_card` and `driving_licence` now have Pydantic schemas
(18, 9 and 13 fields), descriptions on every field, and rules. The drift check
had to be extended to reach them: `check_against_truth` compares the declared
keys against supervision found on disk, and that cannot see
`repair_estimate` at all.

**Where each layout actually lives, which is not uniform:**

| layout | where | field supervision | scored this session |
| --- | --- | --- | --- |
| `claim_form` | standalone corpus + bundles | yes | yes |
| `invoice` | standalone corpus + bundles | yes | yes |
| `pan_card` | **bundles only** | yes, beside the page | yes |
| `driving_licence` | **bundles only** | yes, beside the page | yes |
| `repair_estimate` | **classifier corpus only** | **none** | **no** |

`data/classify` stores page images and `classes.json` and nothing else, so
`repair_estimate` has no `fields` JSON anywhere in the repository. **No F1 is
reported for it, and none is claimed.** Its schema and rules are instead
pinned by a fixture test built from the generator's own layout, and the
generator-derived drift check covers it, so a drifted key still fails loudly.
Getting a real number for it needs `repair_estimate` documents generated with
their supervision — a data change, deliberately not made in a hardening
session.

Two consequences for the harness, both small and both now covered by tests:

- The OCR comparison hardcoded `data/clean/<doc_id>.json` for supervision, so
  every bundle page silently scored `field_accuracy = nan`. A manifest may now
  name its own `json` column.
- `doculens.data.bundles.document_manifest` indexes bundle pages into the same
  shape the resumable comparison already consumes, so `eval-ocr --source
  bundles` needed no new harness. The capture condition comes from the bundle,
  not the filename, because every page in a bundle shares one condition.

### RESOLVED: the timing discrepancy, and a methodological error of mine

Session 3a-fix left this open after I gave three wrong causes. The resolution
needed two measurements, both controlled.

**1. The machine's throughput varies by ~2.2x between measurement windows.**
The same `--probe 5`, same images, same code:

| when | `tesseract_raw` | `paddleocr_raw` |
| --- | --- | --- |
| 14:39 window | 793 ms | 3553 ms |
| 19:12 window | 1789 ms | 7591 ms |

The committed run's figures (2375 / 6894 ms) sit in the slow regime. **The
probe was never biased**; absolute timings on this machine are only
comparable within one window. The cause of the swing is still unidentified --
it is not thermal in the obvious direction (the fast window came *after* 92
minutes of full load), not contention from my own work, and not `nohup`'s
nice value, all measured in Session 3a-fix.

**2. Fork cost is real, ~1.38x, and I wrongly declared it dead.** One process,
one window, same five images, only the resident footprint changed:

| Tesseract | mean | peak RSS |
| --- | --- | --- |
| before PaddleOCR exists | **1292 ms** | 123 MB |
| after PaddleOCR has run | **1787 ms** | 2190 MB |

Tesseract runs as a subprocess, and forking from a 2.19 GB parent costs 38%
more than forking from 123 MB. So the `warm_engines` fix in `f5b5cb8` was
right on its own terms: it charges Tesseract at the rate the real run pays.

**My error, recorded because it is the instructive part.** I retracted the
fork-cost explanation on the strength of "the warmed probe made Tesseract
*faster* (1145 → 793 ms)". That compared a cold probe in one window against a
warm probe in another, and the 2.2x window effect swamped the 1.38x fork
effect and inverted its sign. Two hypotheses were in play and I varied two
things at once. The replacement note was more honest about uncertainty but
still wrong about the mechanism.

Also measured, as asked: **Tesseract alone in a fresh process with PaddleOCR
never imported: 1292-1334 ms** (`tesseract_raw`), against **2375 ms** in the
committed run. Importing `paddleocr` without constructing it costs nothing
(1334 ms, RSS 538 MB); *running* it is what moves RSS to 2.2 GB and the
timing to 1787 ms. One dead end worth recording: importing `paddleocr` does
set `OMP_NUM_THREADS=1`, and Tesseract uses OpenMP, so that looked like the
mechanism -- but forcing the variable to 1 or to 10 with no paddle present
changes nothing (1300 vs 1306 ms). Not the cause.

### Confidence against CER, restated plainly

From the committed 1152-call run. Spearman rho over the 16 condition cells:

| method | confidence range | span | rho | verdict |
| --- | --- | --- | --- | --- |
| `tesseract_raw` | 79.91 - 94.89 | 14.98 | -0.86 | tracks CER |
| `tesseract_pipeline_full` | 87.86 - 93.84 | 5.98 | -0.09 | moves, does **not** track |
| `paddleocr_pipeline_full` | 95.15 - 98.31 | 3.16 | -0.62 | **flat** |
| `paddleocr_raw` | 96.94 - 99.55 | 2.61 | -0.48 | **flat** |

**Plainly: confidence is flat for both PaddleOCR methods** -- 2.6 and 3.2
points across every capture condition, clean to severe. On
`tesseract_pipeline_full`, the configured headline method, it moves 6 points
but at rho -0.09, which is no relationship at all. Only raw Tesseract both
moves and tracks. A confidence threshold alone cannot drive Session 7's
"unreadable document" ESCALATE rule.

### FOUND: CER and field accuracy disagree, and for PaddleOCR they are unrelated

| method | CER | rank by CER | field accuracy | rank by field acc |
| --- | --- | --- | --- | --- |
| `tesseract_pipeline_full` | 0.0089 | **1** | 0.7672 | **3** |
| `tesseract_raw` | 0.0749 | 2 | 0.8790 | 1 |
| `paddleocr_raw` | 0.1704 | 3 | 0.8480 | 2 |
| `paddleocr_pipeline_full` | 0.2259 | 4 | 0.7480 | 4 |

`paddleocr_raw` has **19.2x the CER** of `tesseract_pipeline_full` (0.1704 vs
0.0089) and yet **recovers more field values** (0.8480 vs 0.7672). Within each
method, over its 16 conditions:

| method | rho(CER, field accuracy) |
| --- | --- |
| `tesseract_pipeline_full` | **-0.956** |
| `tesseract_raw` | **-0.892** |
| `paddleocr_raw` | +0.082 |
| `paddleocr_pipeline_full` | +0.062 |

**For Tesseract the two metrics agree almost perfectly; for PaddleOCR they are
uncorrelated.** So on PaddleOCR output a CER figure says nothing about whether
the field values survived, and choosing an engine on CER alone would have
picked `tesseract_pipeline_full` -- the method that destroys decimal points.

### Extraction over bundle documents — pan_card and driving_licence scored

`eval-ocr --source bundles --split test --engines tesseract`, 414 calls over
207 bundle pages, 12 conditions, then extraction over the stored transcripts:
**9,522 field decisions**. These pages were never used to debug the rules, so
the two identity layouts are held out by construction.

| document type | n fields | precision | recall | F1 |
| --- | --- | --- | --- | --- |
| `pan_card` | 324 | 0.9619 | 0.9352 | **0.9484** |
| `claim_form` | 4784 | 0.8877 | 0.8000 | 0.8416 |
| `driving_licence` | 286 | 0.9000 | 0.7867 | 0.8396 |
| `invoice` | 4128 | 0.7927 | 0.7141 | 0.7514 |
| `repair_estimate` | — | — | — | **no documents exist** |

Per OCR source: `tesseract_raw` 0.8426, `tesseract_pipeline_full` 0.7733.

By degradation, with n, because several cells are thin:

| degradation | claim_form | driving_licence | invoice | pan_card |
| --- | --- | --- | --- | --- |
| `none` | 0.909 (n=2756) | 0.962 (n=78) | 0.826 (n=2448) | 0.962 (n=234) |
| `jpeg` | 0.929 (n=312) | 0.949 (n=78) | 0.901 (n=192) | 0.944 (n=18) |
| `noise` | 0.923 (n=52) | — | 0.854 (n=48) | 1.000 (n=18) |
| `blur` | 0.897 (n=156) | — | 0.787 (n=144) | — |
| `skew` | 0.780 (n=468) | 0.699 (n=78) | 0.690 (n=384) | 1.000 (n=18) |
| `lowlight` | 0.596 (n=1040) | 0.641 (n=52) | 0.472 (n=912) | 0.794 (n=36) |

**The thin cells must not be read as results.** Bundle conditions are not
balanced -- 120 of 207 pages are clean, and the identity layouts have 18 to 78
field decisions per condition, so a single page moves a cell by several
points. `pan_card` at 1.000 under `noise` and `skew` is one page each.

**One apparent reversal, which is composition again.** Averaged over its
pages, `driving_licence` is far better under the pipeline (0.9544) than raw
(0.7092) -- the opposite of every other layout. Per condition it is the same
story as everywhere else:

| `driving_licence` | `tesseract_raw` | `tesseract_pipeline_full` |
| --- | --- | --- |
| `none` 0 | 0.974 | 0.949 |
| `jpeg` 2 | 0.974 | 0.923 |
| `lowlight` 2 | **0.000** | 0.923 |
| `lowlight` 3 | **0.000** | 1.000 |
| `skew` 3 | 0.377 | 0.987 |

Raw wins where the page is readable and collapses to zero on `lowlight` 2-3,
exactly as on the standalone corpus. The average flips only because 30% of
`driving_licence` pages are `skew` 3 and 20% are `lowlight`. `pan_card` shows
the same shape (raw 0.991 clean, 0.000 on `lowlight` 3).

**So the pattern is uniform across all four scored layouts**: raw Tesseract is
the better input on readable pages, and useless on severe lowlight, where the
pipeline rescues it. Which transcript to trust is a per-page decision, not a
per-corpus one -- which is what the Session 7 notes now say.

### Amount reliability — rules extractor, test split (DEVELOPMENT)

Every answered amount field parsed to a number and compared with the printed
figure:

| dataset | OCR source | n | exact | within 1% | **off by >10x** | median ratio |
| --- | --- | --- | --- | --- | --- | --- |
| test (dev) | `tesseract_raw` | 1117 | 0.8997 | 0.9338 | **0.0242** | 1.000 |
| test (dev) | `tesseract_pipeline_full` | 1280 | 0.2961 | 0.9383 | 0.0578 | 1.000 |
| test (dev) | `paddleocr_raw` | 1074 | 0.4972 | 0.7160 | 0.2179 | 1.000 |
| test (dev) | `paddleocr_pipeline_full` | 1125 | 0.1591 | 0.3822 | **0.5911** | **0.001** |
| val (held out) | `tesseract_raw` | 558 | 0.8835 | 0.9158 | 0.0197 | 1.000 |
| val (held out) | `tesseract_pipeline_full` | 640 | 0.3047 | 0.9359 | 0.0594 | 1.000 |
| bundles (test) | `tesseract_raw` | 562 | 0.9395 | 0.9573 | 0.0178 | 1.000 |
| bundles (test) | `tesseract_pipeline_full` | 700 | 0.1629 | 0.9371 | 0.0586 | 1.000 |

The pattern reproduces on held-out and bundle data: raw Tesseract reads an
amount exactly 88-94% of the time, the pipeline 16-30%, and the pipeline's
share of order-of-magnitude errors is 2.4-3.3x raw's. PaddleOCR with the
pipeline is the only configuration where amounts are unusable outright.

Two different failures, as in Session 4: Tesseract+pipeline loses the paise
(exactness collapses, magnitude survives at 93.8% within 1%); PaddleOCR
+pipeline loses the magnitude (59.1% off by more than 10x, median ratio
0.001 -- a thousandfold error).

### The hallucination metric's blind spot, quantified

`hallucination_rate = 0.0` for the rules extractor is **true by construction,
not a quality result**: the extractor can only copy substrings of the
transcript, so every value it reports is necessarily present in it. The
property is asserted in a test so the figure means something, and it must
never be quoted as evidence that extraction is reliable.

What it does **not** detect is a real value assigned to the **wrong field**.
Counting answered-but-wrong values that are some *other* field's correct value
on the same page:

| OCR source | wrong answers | another field's value | share |
| --- | --- | --- | --- |
| `paddleocr_raw` | 1895 | 884 | **46.7%** |
| `paddleocr_pipeline_full` | 2161 | 433 | 20.0% |
| `tesseract_pipeline_full` | 1684 | 0 | 0.0% |
| `tesseract_raw` | 526 | 0 | 0.0% |

**1317 field values were another field's value, and every one counts as
grounded.** It is concentrated entirely in PaddleOCR, whose detached-value
layout makes misassignment the dominant error, and it is zero for Tesseract.
A metric that reports 0.0 hallucination on `paddleocr_raw` while 46.7% of its
wrong answers are mislabelled real values is measuring the wrong thing on its
own. Field-level exact match is what catches these; the two are needed
together.

### Structured-output mode per arm of the key-constraint experiment

PLAN.md previously gave the three arms' F1 without saying which provider mode
each used, which matters because the modes fail differently.

| arm | prompt names keys | schema | `structured_mode` | n calls | invented keys | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| strict | yes | `strict_model` | `json_schema` | 30 | 0 | 0.7767 |
| loose | yes | `LooseExtraction` | `json_schema` | 10 | 0 | 0.7720 |
| strict (paired subset) | yes | `strict_model` | `json_schema` | 10 | 0 | 0.7720 |
| unnamed | **no** | `LooseExtraction` | **`json_object`** | 5 | 24 of 47 | **0.3344** |

The unnamed arm had to drop to `json_object`, and that is itself a result: with
`json_schema` enforcement on, withholding the key names made the model return
a bare JSON array instead of the object, and Groq rejected the request with
HTTP 400 before any key could be inspected. So the unnamed arm differs from
the others in **two** ways, not one -- no key names *and* no provider-side
enforcement -- and its 0.3344 should not be read as isolating the key names
alone. What it does show directly is the key drift: 24 invented names out of
47 distinct, and 63 of 126 answered rows carrying a key nothing can match.

### Exact composition of the 30-transcript LLM sample

`openai/gpt-oss-20b`, `schema_mode: strict`, `structured_mode: json_schema`,
`reasoning_effort: low`, seed 42. 13 documents, all 16 conditions, all 4 OCR
sources, 15 claim forms and 15 invoices, 750 field decisions.

| OCR source | calls |
| --- | --- |
| `tesseract_raw` | 8 |
| `tesseract_pipeline_full` | 8 |
| `paddleocr_raw` | 7 |
| `paddleocr_pipeline_full` | 7 |

Documents drawn: doc_003, doc_006, doc_007, doc_008, doc_009, doc_015,
doc_018, doc_028, doc_035, doc_038, doc_041, doc_044, doc_048. The full
(document, condition, source) list is in
`results/extraction_long__llm_strict.csv`; no cell has more than one call, so
**no single cell supports a claim** -- only the aggregate does, weakly.

### A floor on exact match: trailing spaces in the supervision

Two of 1378 `claim_form` field values on clean ground-truth text are recorded
with a trailing space (`'Khora '`), which Faker produced and the generator
stored verbatim. Exact match scores them wrong however correct the reading is;
the `normalised` column accepts them. It is 0.15% of claim-form fields, so it
changes nothing material, but it is why `normalised_recall` sits slightly
above `recall` on clean pages and is not a bug in the extractor.


## Session 5 — RAG (done)

- [x] `Embedder` and `VectorStore` Protocols, config-selected, with a
      deterministic offline default available
- [x] `Retriever.search` returns `RetrievedChunk` with `source` always
      populated for citation
- [x] Retrieval quality measured on a labelled query set; numbers in
      `results/retrieval_*.csv`
- [x] Index build reproducible and cached, with a manifest that refuses a
      stale or cross-embedder load; no network at test time
- [x] **Retrieval eval covers all 52 clauses**, two queries each, not only the
      rule-linked seven
- [x] Hybrid BM25 + dense with reciprocal rank fusion; reranker behind a flag,
      off by default
- [x] Grounded-justification check with a score and typed violations
- [x] CLI `build-index`, `search`, `eval-retrieval`; 79 new tests (744 total),
      offline, no network, no key
- [ ] **Still open:** retrieved text is wrapped by `guarded_messages` wherever
      it reaches a model, but no injection fixture exists *through the
      retrieval path* yet. The clause corpus is authored by this project and
      contains no injected text, so the fixture needs a deliberately poisoned
      clause. Session 6 or 7 work, and listed here rather than ticked.

### READ THIS BEFORE ANY NUMBER BELOW

**The corpus and the queries are both synthetic and both written by the same
author.** The 52 clauses were written for this project; the 116 queries were
written against those clauses, by me, with them in view. That is the strongest
caveat on every figure in this section and it cuts one way: a query written
while looking at the clause it should find will share that clause's framing
even when the author is deliberately paraphrasing. **These numbers are
optimistic for real policy wordings and real claim-handler questions, and the
size of the gap is not quantified**, because quantifying it needs a corpus and
a query set this project does not have.

Three mitigations are in place. None of them closes that gap:

- Every query is phrased as the *issue*, never as a restatement of the clause.
  Enforced by a test: **no query shares a five-word span with any clause it is
  labelled against**, and no query contains a clause identifier.
- The clause id is excluded from the indexed text, so a lexical retriever
  cannot win by matching an identifier the query happens to carry.
- Queries were split into dev and test **before** any tuning. Fusion was tuned
  on dev alone and test was scored **once**. A test in
  `tests/test_retrieval_evalset.py` makes `tune_fusion` raise if it is handed
  anything but dev queries, so the discipline is enforced rather than
  conventional.

### The query set

| | count |
| --- | --- |
| queries | 116 |
| single-clause | 104 (2 per clause x 52) |
| multi-clause | 12 |
| dev / test | 58 / 58 |
| clauses covered | **52 of 52**, and all 52 appear in *both* splits |

`data/retrieval/queries.csv`. Both splits cover the whole corpus, so a
per-clause weakness cannot hide in whichever split is not being reported.

### Chunking: one clause, one chunk

Not a default, a decision. The corpus is 52 self-contained provisions averaging
232 characters with a maximum under 700, each with its own identifier and
citable source. Splitting one would produce fragments less retrievable than the
whole and would break the property the agent depends on — a retrieved passage
must name the rule it came from. The chunk id *is* the clause id. This is the
first thing to revisit if the corpus ever holds real multi-page wordings.

What *is* built here is the indexed text, which is not the clause body: title
and category are prepended, because POL-001 is titled "Commencement of cover"
and its body says "commences", so a query about when cover *starts* has only
the title to match on. BM25 and the embedder see identical text, or their
fusion would be combining rankings over two different corpora.

### Fusion tuned on dev only

36 grid points over `rrf_k` x `bm25_weight` x `dense_weight`, maximising
recall@5 on the 58 dev queries. Best: **`rrf_k=10`, `bm25_weight=0.5`,
`dense_weight=1.5`** (dev recall@5 0.8793, MRR 0.6335).

**The paper's default `rrf_k=60` was actively bad here, and the reason is
worth recording.** With 52 documents and a candidate depth of 20, the gap
between rank 1 and rank 20 is 1/61 vs 1/80 — smaller than the bonus a document
gets for appearing in both lists at all. So a clause the dense arm ranked
*first* lost to one both arms ranked poorly. Observed directly: "the driver had
been drinking when it happened" put POL-039 (driving under the influence) first
in the dense arm at 0.4673, and `rrf_k=60` fusion dropped it below POL-007
(mid-term cancellation), which both arms had returned weakly. `rrf_k=10`
restores rank sensitivity. A test pins this behaviour in both directions.

The weights say what the per-arm numbers say: dense carries this corpus and
lexical matching is the junior partner.

### TEST SPLIT — 58 queries, scored once

`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 dims,
numpy exact store, fusion as tuned above.

| retriever | recall@1 | recall@3 | recall@5 | recall@10 | precision@5 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | 0.5948 | 0.8190 | 0.8276 | 0.8966 | 0.1828 | 0.7340 |
| dense | 0.5172 | 0.8190 | 0.8879 | 0.9310 | 0.1966 | 0.6893 |
| hybrid | 0.5690 | 0.8707 | 0.9310 | 0.9655 | 0.2069 | 0.7464 |

**Nothing is bolded in that table, because Session 5b showed almost none of
these differences is separable.** Paired bootstrap over the same 58 queries
puts only two of fifteen pairwise differences outside zero, both of them
hybrid over dense: recall@3 (+0.0517, CI [-0.1121, -0.0086]) and MRR (+0.0572,
CI [-0.1064, -0.0102]). Hybrid's +0.1034 recall@5 lead over BM25 has an
interval of [-0.2155, +0.0086] and BM25's +0.0259 recall@1 lead over hybrid
has [-0.1207, +0.1724]; neither is established. The defensible summary is
**hybrid is at least as good as either arm everywhere and measurably better
than dense at recall@3 and MRR.** See Session 5b for the intervals and for why
BM25's apparent recall@1 lead is an artefact of lexical overlap.

By query kind, with n, because one of these groups has six members:

| retriever | kind | n | recall@5 | precision@5 | MRR |
| --- | --- | --- | --- | --- | --- |
| hybrid | single | 52 | 0.9231 | 0.1846 | 0.7364 |
| hybrid | multi | **6** | 1.0000 | 0.4000 | 0.8333 |
| dense | single | 52 | 0.8846 | 0.1769 | 0.6951 |
| dense | multi | **6** | 0.9167 | 0.3667 | 0.6389 |
| bm25 | single | 52 | 0.8269 | 0.1654 | 0.7161 |
| bm25 | multi | **6** | 0.8333 | 0.3333 | 0.8889 |

**The multi-clause rows are six queries each. Hybrid's 1.0000 is 6 for 6 and
is not a result**; one query moves it by 0.167. They are reported because the
alternative is to report only the easy half of the eval.

**precision@k on a single-clause query is capped at 1/k by construction** —
with one relevant clause, precision@5 cannot exceed 0.2. It is reported rather
than hidden, and it is only informative on the multi-clause rows.

### DEV SPLIT, for comparison — and the variance is large

| retriever | recall@1 | recall@5 | recall@10 | MRR |
| --- | --- | --- | --- | --- |
| bm25 | 0.4138 | 0.6724 | 0.7931 | 0.5532 |
| dense | 0.4310 | 0.8448 | 0.9310 | 0.6152 |
| hybrid | 0.4397 | 0.8793 | 0.9310 | 0.6335 |

BM25's recall@5 is 0.6724 on dev and 0.8276 on test — **a 15-point swing
between two 58-query halves of the same set**. Hybrid moves 5 points the same
way. With 58 queries a single query is worth 1.7 points of recall, so
differences of a few points between retrievers here are not separable, and the
ranking at recall@5 and MRR (hybrid > dense > bm25, consistent across both
splits) is the part worth believing.

### Embedders and stores

| component | default | alternative |
| --- | --- | --- |
| embedder | `sentence_transformers` (384d, ~915 MB cached) | `tfidf` — TF-IDF + truncated SVD, offline, deterministic |
| store | `numpy` — exact brute force | `faiss` — flat inner product |

**The offline fallback is not reported as "dense".** TF-IDF+SVD is classical
latent semantic indexing, not a neural embedding, and an LSA arm labelled
"dense" would invite a conclusion about neural retrieval from a word-count
model. Each embedder reports its own `name` and `version`, both written into
the index manifest, and the manifest is checked on load: **an index built with
one embedder cannot be queried with another.** That failure does not announce
itself otherwise — the search succeeds, the scores look like scores, and the
ranking is meaningless.

`numpy` is the default store because for 52 vectors of 384 dimensions it is a
78 KB matrix, and an exhaustive dot product over it is both faster and *exact*
where an approximate index would be neither. `faiss` is implemented and
selectable so the Protocol is shown to work against a real vector database
rather than only against the implementation written to fit it; it returns the
same top-3 as `numpy` on the spot checks.

### Groundedness

Two failures, checked separately because they need different fixes:

- **`unknown_rule`** — the citation names a clause that does not exist.
- **`unretrieved_rule`** — the clause is real but the retriever never returned
  it for this query. Checked against the retrieved set, not the corpus,
  because a citation naming a real clause the pipeline never surfaced is a
  lucky guess, and crediting it would hide a retrieval failure behind a
  plausible answer.
- **`quote_not_found`** — the quoted span is not in that clause's text.
  Matching forgives whitespace and case and nothing else: a check loose enough
  to accept a paraphrase would accept "cover begins the day the premium is
  paid" as a quotation of POL-001, which says the opposite of POL-002.
- **`quote_too_short`** — under 12 characters. "shall" appears throughout the
  corpus and identifies nothing.

**A justification with no citations scores 0.0, not 1.0.** The tempting
convention — "none of its citations were wrong" — would rank an answer with no
evidence as perfectly grounded.

### Session 5 decisions

- **BM25 is implemented here rather than installed.** Forty lines against a
  pinned dependency, for a formula that is fixed. It also keeps the tokeniser
  visible, which is most of what BM25 is: no stemming and no stop-word list,
  because "shall" and "not" carry meaning in legal prose and a stemmer would
  collapse "insured" and "insurer" — two different parties — into one token.
- **BM25's `k1` and `b` are exposed but deliberately not tuned.** With 52
  documents, fitting two more parameters on 58 dev queries would fit the eval
  set rather than improve retrieval.
- **The reranker is off by default.** It is one cross-encoder forward pass per
  candidate, and this evaluation has not shown the fused ordering to be the
  weak link. Paying for a model to fix an undemonstrated problem is how a
  pipeline gets slow for nothing.
- **Dependency pins were chosen by checking what they would move.**
  `sentence-transformers==3.3.1` downgrades `huggingface-hub` from 2.5.0 to
  0.36.2, which `timm` also depends on; `6.3.0` installs alongside the
  existing numpy 2.2.6, cv2 5.0.0 and torch 2.15.0 without touching any of
  them. Verified by re-running the full suite, including the v1 reproduction
  tests, after installing. `requirements.txt` was not edited; the pins are in
  the `ml` extra.
- **The model download is 915 MB**, not the ~470 MB the model card implies,
  because the repository ships several weight formats. Under the 1 GB bar set
  for this session, so it went ahead without asking, but it is recorded
  because it is close to the line.

### Two environment quirks found and handled

- **sklearn's randomized SVD emits three spurious RuntimeWarnings** on a
  matrix this sparse ("divide by zero", "overflow", "invalid value"). The
  output vectors are clean — checked for NaN and inf — and `algorithm="arpack"`
  reaches the identical 0.9875 explained variance with no warnings and is
  deterministic as well. Switched.
- **numpy 2.2.6 on this machine emits the same three warnings from *any*
  float32 matmul**, including `np.random.normal(size=(52, 384)) @ its own
  first row` with no project code involved: the BLAS path leaves FPU exception
  flags set and numpy reports them. The result is finite and bit-identical.
  Suppressed narrowly in `NumpyStore.search`, and the invariant the warning
  would have flagged is **asserted instead** — a non-finite score now raises.
  Suppressing a warning without checking the thing it warned about is how a
  real numerical fault gets missed.

## Session 5b — Retrieval hardening

Hardening only. No Groq calls, Session 6 not started. Three of the four
findings below weaken a claim Session 5 made.

- [x] Session 5 confirmed committed at `28264c0`, clean tree, 748 tests, ruff clean.
- [x] Leakage measured: IDF-weighted overlap of each query with its gold clause
      against every non-gold clause, and retrieval scored on low- and
      high-overlap halves separately.
- [x] Paired bootstrap confidence intervals over the 58 test queries; README
      and PLAN wording corrected where it outran them.
- [x] 30 out-of-corpus queries, 15 dev / 15 test, splits fixed before scoring.
      Support gate chosen on dev, reported on test, exposed as `supported`.
- [x] 27 new tests (775 total), offline, no network, no key.

### Leakage: the queries do not favour their gold clause

IDF-weighted lexical overlap, over all 116 queries. `gold_overlap` is the mean
over a query's gold clauses; `best_other_overlap` is the highest over the 51
or 50 clauses that are *not* gold.

| | mean | median | min | max |
| --- | --- | --- | --- | --- |
| `gold_overlap` | 0.5097 | 0.4928 | 0.0000 | 1.0000 |
| `best_other_overlap` | 0.5070 | 0.4752 | 0.2319 | 1.0000 |
| `margin` | **+0.0026** | 0.0000 | -0.7253 | +0.7016 |

**The gold clause has essentially no lexical advantage: a mean margin of
+0.0026, and for 62 of 116 queries some non-gold clause overlaps more than the
gold one.** That is the reassuring half of this check.

### But BM25's score depends almost entirely on that overlap

Test split, split at the median gold overlap (0.5161), 29 queries each side:

| retriever | recall@5 high | recall@5 low | **drop** | MRR high | MRR low | **drop** |
| --- | --- | --- | --- | --- | --- | --- |
| bm25 | 1.0000 | 0.6552 | **-0.3448** | 0.9425 | 0.5254 | **-0.4171** |
| dense | 0.9310 | 0.8448 | -0.0862 | 0.6906 | 0.6879 | -0.0027 |
| hybrid | 0.9655 | 0.8966 | -0.0689 | 0.7713 | 0.7216 | -0.0497 |

**Yes, the low-overlap half is much worse — for BM25 specifically.** It is
perfect at recall@5 on the high-overlap half and 0.6552 on the low-overlap
half, and its MRR falls by 0.42. Dense barely moves (MRR -0.0027). Hybrid
tracks dense.

**This retracts a Session 5 claim.** Session 5 reported BM25 as the best
retriever at recall@1 (0.5948 against hybrid's 0.5690) and explained it as
exact lexical matching paying off. The split shows that lead lives entirely in
the high-overlap half, where BM25 scores 0.8621 at recall@1 against 0.3276 on
the low-overlap half. On the queries that share least vocabulary with their
clause — the ones nearest to a real user's phrasing — hybrid leads BM25 at
recall@1 by 0.5345 to 0.3276.

### Significance: almost nothing is separable

Paired bootstrap, 10,000 resamples of the 58 test queries, 95% intervals.
Paired because all three retrievers answer the same queries; resampling
queries rather than cells because the query is the independent unit.

| metric | comparison | mean diff | 95% CI | separable |
| --- | --- | --- | --- | --- |
| recall@1 | bm25 - dense | +0.0776 | [-0.0776, +0.2328] | no |
| recall@1 | bm25 - hybrid | +0.0259 | [-0.1207, +0.1724] | no |
| recall@1 | dense - hybrid | -0.0517 | [-0.1379, +0.0345] | no |
| recall@3 | bm25 - dense | 0.0000 | [-0.1207, +0.1207] | no |
| recall@3 | bm25 - hybrid | -0.0517 | [-0.1724, +0.0690] | no |
| recall@3 | dense - hybrid | -0.0517 | [-0.1121, -0.0086] | **yes** |
| recall@5 | bm25 - dense | -0.0603 | [-0.1810, +0.0690] | no |
| recall@5 | bm25 - hybrid | -0.1034 | [-0.2155, +0.0086] | no |
| recall@5 | dense - hybrid | -0.0431 | [-0.1034, +0.0000] | no |
| recall@10 | bm25 - dense | -0.0345 | [-0.1293, +0.0603] | no |
| recall@10 | bm25 - hybrid | -0.0690 | [-0.1466, +0.0086] | no |
| recall@10 | dense - hybrid | -0.0345 | [-0.0862, +0.0000] | no |
| MRR | bm25 - dense | +0.0447 | [-0.0797, +0.1686] | no |
| MRR | bm25 - hybrid | -0.0125 | [-0.1199, +0.0993] | no |
| MRR | dense - hybrid | -0.0572 | [-0.1064, -0.0102] | **yes** |

**Two of fifteen differences are separable, and both are the same one: hybrid
beats dense, on recall@3 (+0.0517) and MRR (+0.0572). Nothing involving BM25
is separable at any cut-off.**

**This retracts two more Session 5 claims.** Session 5 said hybrid "wins at
every deeper cut-off and on MRR" and that "BM25 is the best retriever at
recall@1". With 58 queries neither survives: hybrid's recall@5 lead over BM25
is +0.1034 with an interval of [-0.2155, +0.0086], and BM25's recall@1 lead
over hybrid is +0.0259 with [-0.1207, +0.1724]. Both documents now say only
what the intervals support. The defensible summary is: **hybrid is at least as
good as either arm everywhere and measurably better than dense at recall@3 and
MRR; its advantage over BM25 is not established on 58 queries.**

### Unanswerable queries: the fused score cannot gate support

30 out-of-corpus queries in `data/retrieval/unanswerable.csv`, 15 dev / 15
test, splits assigned when the queries were written and before any score was
computed. Two thirds are insurance-adjacent hard negatives — health room
rent, maternity waiting, no-claim bonus, ombudsman escalation, portability,
reinsurance retention — because a gate that only rejects weather forecasts is
not worth having.

Top-1 score distributions, all 146 queries:

| retriever | answerable median | unanswerable median | answerable range | unanswerable range |
| --- | --- | --- | --- | --- |
| bm25 | 8.6193 | 4.9330 | 3.28 - 20.81 | 2.63 - 8.32 |
| dense | 0.5276 | 0.3880 | 0.25 - 0.77 | 0.15 - 0.55 |
| hybrid | **0.1780** | **0.1611** | 0.136 - 0.182 | 0.136 - 0.178 |

**Said plainly: the scores do not separate, and the hybrid fused score
separates least.** It spans 0.136 to 0.182 in total, because reciprocal rank
fusion discards magnitude and keeps ranks — a query whose top hit is rank 1 in
both arms scores the same whether that hit is relevant or the nearest of 52
irrelevant clauses. Best achievable with a single score threshold on dev,
minimising the two error rates together:

| signal | best dev threshold | missed support | false support | sum |
| --- | --- | --- | --- | --- |
| bm25 top-1 | 6.5357 | 0.276 | 0.000 | 0.276 |
| dense top-1 | 0.4495 | 0.345 | 0.067 | 0.411 |
| hybrid top-1 | 0.1676 | 0.328 | 0.133 | **0.461** |

So the alternative signal was tested on dev, as planned: **a dense cosine
floor plus a minimum count of shared informative query terms.** Two
normalisations were tried and one discarded — BM25 score per informative query
term was *worse* (at zero false support it missed 58.6% of answerable
queries), so it is not used.

Chosen on dev for a **safety** objective — a missed support costs an
unnecessary escalation, a false support lets a decision proceed on no
evidence — so false support is minimised first:
**`min_dense_similarity: 0.45` and `min_bm25_terms: 2`.**

| split | missed support on answerable | false support on unanswerable |
| --- | --- | --- |
| dev (tuning) | 0.414 (24/58) | 0.000 (0/15) |
| **test (reported once)** | **0.190 (11/58)** | **0.067 (1/15)** |

The single false support on test is `what discount applies after a year with
no claims made` — the no-claim bonus, which the corpus does not cover but
which sits close to its claims vocabulary (cosine 0.499, 2 shared terms). A
reasonable near-miss rather than a surprising one.

**Honest reading of these two rates.** A 19% missed-support rate means nearly
one answerable question in five would be escalated with "no supporting rule
found" when a rule exists. That is the safe direction, but it is not a small
cost, and the dev half was worse still at 41% — another reminder that 58- and
15-query halves do not pin a rate to better than a few tens of percent. The
gate is defensible as a safety floor and should not be described as accurate.

On dev the gate's misses concentrated in the low-overlap half (0.483 against
0.276), which would have made it biased against exactly the queries retrieval
finds hardest. **On test that did not reproduce** (0.172 low against 0.207
high). With 29 queries a side, neither pattern is established.

### Found by a test: the cosine floor does not transfer between embedders

0.45 was tuned against `paraphrase-multilingual-MiniLM-L12-v2`. Under the
offline TF-IDF+SVD embedder, an unrelated weather question scores **0.461** —
above the floor. So `rag.support.min_dense_similarity` is a property of the
embedding space, and changing `rag.embedder` without re-tuning it silently
weakens the gate. The shared-term check is what keeps the gate working under
both embedders, and it is the reason the gate is a conjunction rather than a
cosine threshold alone. Pinned by a test so it cannot become a surprise.

## Session 6 — MCP server (done)

- [x] The six tools in `services.base.PLANNED_TOOLS` exposed, each a thin
      wrapper over already-tested code. A test asserts the server exposes
      exactly those names in that order.
- [x] Pydantic input and output models per tool, `extra="forbid"`; schema
      violations returned as typed tool errors, never raised
- [x] The server starts and lists its tools in a test, offline, over a **real
      stdio transport**
- [x] No reimplementation: for **all six** tools a test asserts the output
      equals calling the underlying component directly
- [x] Tool catalogue and run instructions in `docs/MCP.md`
- [x] `serve-mcp` CLI command; `mcp==2.3.0` pinned in the `agent` extra
- [x] 57 new tests (834 total): 54 in `tests/test_mcp_tools.py` and 3 README guards; offline, no network, no key

### Architecture

Two layers, tested separately on purpose.

| module | role | needs `mcp`? |
| --- | --- | --- |
| `services/models.py` | Pydantic inputs and outputs, `ImageRef`, `ToolError` | no |
| `services/tools.py` | `DocuLensTools`: validation, dispatch, the six tools | no |
| `services/mcp_server.py` | translates MCP's list/call onto the service | yes, lazily |

The adapter is deliberately thin so that "the server lists its tools" is a
cheap test and so almost everything is verifiable without the protocol.
**50 of the 54 tests run on a clone without `mcp`** (measured by hiding the
package and re-running); exactly the 4 that speak the protocol skip. An earlier
draft gated the whole module with a module-level `importorskip`, which would
have skipped all 50 service tests -- the ones that exist precisely because that
layer has no MCP dependency. Caught by reading it back, and fixed.

### Decisions

- **Errors are results, not exceptions.** A raised exception crossing an MCP
  boundary becomes a transport failure, which tells a model its arguments were
  wrong only by accident. The typed body names the field and the reason, sets
  `is_error`, and leaves the session usable; a test sends a bad call and then a
  good one on the same session. A misspelled argument is reported as *both* the
  missing `text` and the unexpected `txet`.
- **Components are built on first use.** The retrieval index loads a ~915 MB
  model. Listing tools builds nothing; a test asserts that. Measured startup to
  `initialize` plus `list_tools` is **1.02 s** (median of five, 1.02-1.04 s),
  almost all of it imports.
- **Image paths are confined to the repository root, symlinks included.** A
  server reading paths a model supplied has to refuse `../../etc/passwd`, and
  resolution happens *before* the containment check so a link cannot smuggle a
  path out. Tested through a real symlink, and over the real transport.
  `validate_claim`'s `bundle_id` becomes a directory name, so it is restricted
  to a plain identifier.
- **Tools that return document text say it is untrusted in their own
  description**, and the server sends the same instruction on `initialize`,
  because that is where a model actually reads it. The test for the
  initialise-time instruction was originally wrapped in `if instructions:` and
  so would have passed vacuously if the server sent nothing; it now fails in
  that case. An injection fixture through `extract_fields` asserts the output
  keys are unchanged and that no `decision` or `status` field can appear.
- **`classify_document` and `search_policy_rules` carry their caveats in every
  result** — synthetic templates, and a synthetic same-author corpus — because
  those are the two numbers most likely to be over-read once they are detached
  from this repository.

### DEVIATION FROM THE ORIGINAL PLAN: what `validate_claim` is

`services/base.py` described it as a "future agent loop over the four tools
above". It is not. It wraps `RuleEngine.evaluate` over a **stored** bundle by
id, because the Session 6 requirement is a thin wrapper over already-tested
code and an agent loop is Session 7's work. Recorded here, and the stale
docstring in `base.py` is corrected rather than left describing a plan the code
no longer follows.

**The consequence is the most important limitation in this session.** It
decides from the generator's recorded structured `fields`, never from OCR or
extraction output. And **0 of all generated documents carry a measured
`ocr_confidence`**, so the `min_confidence: 55.0` branch of the
unreadable-document rule — flagged as inert back in Session 1b — **still has
never fired on real data**. A `validate_claim` ACCEPT is evidence the rules are
coherent, not that the pipeline copes with degraded pages. Every result carries
a `basis` field saying so, a test pins the description, and a test pins the
measured fact (zero documents with a confidence) so that the note cannot go
stale: if bundles ever start carrying one, that test fails and the note gets
rewritten, rather than the test being loosened.

**For Session 7:** the agent must supply what this tool does not — extracted
fields from a real OCR read, and a measured Tesseract-raw confidence for the
gate. Wiring `ocr_confidence` into bundles is the unfinished half of the
Session 1b gap, and it is the thing standing between "the rules work" and "the
system decides".

### Things found while building it

- **MCP 2.3 is not the MCP I assumed.** The 1.x decorator style
  (`@server.list_tools()`) does not exist; the server takes `on_list_tools` and
  `on_call_tool` callbacks on the constructor, results use `input_schema` and
  `is_error` (snake_case), and `stdio_client` takes `StdioServerParameters`.
  Code written against one does not run against the other, which is why the
  pin is `==2.3.0` and not `>=`. Found by the first run failing, then by
  reading the signature rather than guessing again.
- **The default config path is relative**, so a client launching the server
  from another directory fails with "config file not found". Verified that an
  absolute `--config` works from `/tmp`, including a real `run_ocr` on a
  repository-relative path, and documented it.
- **Two claims in my first draft of `docs/MCP.md` were wrong and were caught by
  checking them**: that startup was "well under a second" (measured 1.02 s), and
  that every tool's output was tested against the direct call (three of six
  were; the other three tests were then written).

### Not verified

**No MCP client application has been tried.** Everything above was verified
with the SDK's own stdio client. The configuration snippet in `docs/MCP.md` is
the standard shape and has not been run against Claude Desktop, Claude Code or
any other client, and the document says so.

## Session 7 — Agent

- [ ] Agent loop emits a Pydantic `Decision` carrying the cited evidence it relied on
- [ ] The four ESCALATE rules from CLAUDE.md enforced and unit-tested one by one
- [ ] Injection tests prove document and retrieved text cannot alter tool use or decision rules
- [ ] Fully deterministic under `MockLLM`, with the complete tool-call trace recorded
- [ ] PII masked in every log line the loop emits
- [ ] **Agent tests use `ScriptedLLM`, not `MockLLM`.** The four ESCALATE rules and the injection defences are only meaningfully tested against a model that returns a *specific* wrong answer: a hallucinated field, or a reply that complies with an instruction embedded in a document. A hash-derived mock cannot produce either, so a suite built on it would pass while proving nothing about the safety behaviour.
- [ ] **No agent quality number from a mock or a script.** Scripted fixtures prove the loop handles a given reply correctly; they say nothing about how often a real model produces that reply. Agent quality comes from the real-LLM sample only, labelled with model and sample size.
- [ ] **ESCALATE when raw-input and pipeline OCR disagree on an amount beyond a configured tolerance.** Session 4b measured why: on the same pages, `tesseract_pipeline_full` reads an amount exactly 29.6% of the time against `tesseract_raw`'s 90.0%, and `paddleocr_pipeline_full` is off by more than 10x on 59.1% of amounts with a median ratio of 0.001. Both transcripts are already stored by `eval-ocr` at no extra OCR cost, so reading an amount twice is free. Agreement within tolerance is weak evidence the value is right; disagreement is strong evidence it is not, and the agent must not pick a side. Tolerance belongs in config (a relative one, since the common failure is a factor of 100, not a few paise). This is an ESCALATE, never a silent preference for one engine.
- [ ] **Primary OCR is Tesseract on the raw image; the pipeline read is a fallback, not the default.** Session 4b settled this on held-out and bundle data, not on the development split. Raw Tesseract is the better input on every readable condition and on every one of the four scored layouts: it reads an amount exactly 88-94% of the time against the pipeline's 16-30%, and its field F1 leads on clean, blur, jpeg and noise pages. It has exactly one failure mode, and it is total -- on `lowlight` 2-3 it collapses to **0.0000** field F1 while the pipeline holds 0.79-1.00. So the agent reads raw first and falls back to the pipeline read, rather than preprocessing everything and paying 0.15-0.49 F1 on every readable page for insurance against two conditions. **PaddleOCR is not in the default agent path**: it loses to Tesseract on CER, WER and field accuracy, the pipeline costs it a further 5.5 CER points, and 59.1% of the amounts it reads through the pipeline are off by more than 10x. It stays available by config for comparison work.
- [ ] **For the record, there was no "retry with the learned engine" line in PLAN.md to replace.** The nearest thing was a *prediction* in `docs/EXTENDING.md` -- "a learned recogniser trained on photographs may do better on the raw image than on a binarised one, which is exactly why the comparison is worth running". The comparison has now been run and the prediction did not hold: PaddleOCR was worse than Tesseract on raw input, and preprocessing hurt it more than it hurt Tesseract. That doc now records the measured answer instead of the guess.
- [ ] **The confidence gate reads Tesseract raw confidence and nothing else.** It is the only one of the four methods where confidence both moves and tracks error: 14.98 points of range across the 16 conditions at Spearman rho -0.86. The others cannot carry a gate -- `paddleocr_raw` spans 2.61 points and `paddleocr_pipeline_full` 3.16, which is flat, and `tesseract_pipeline_full` moves 5.98 points at rho -0.09, which is no relationship at all. So reading a confidence value off a pipeline or PaddleOCR transcript and thresholding it would be thresholding noise. The fallback trigger is therefore: raw mean confidence below the configured threshold, on the raw transcript only.
- [ ] **The amount cross-check uses a relative tolerance of 1 per cent.** Chosen against the measured distribution rather than picked: of the amounts Tesseract reads, 93.4% (raw) and 93.8% (pipeline) land within 1% of the printed figure, while the failures that matter are factors of 100 to 1000 (median ratio 0.001 for `paddleocr_pipeline_full`). A 1% band therefore separates "the paise were lost" from "the magnitude is wrong" almost perfectly, and it is relative because the error is multiplicative. Disagreement beyond 1% between the raw and pipeline reads is an ESCALATE; the agent never picks a side.
- [ ] **The groundedness check must verify an evidence span sits next to its field's label, not merely somewhere on the page.** Session 4b measured why substring containment is not enough: **1,317 wrong answers were another field's correct value** on the same document, and every one of them passed the containment check because the text genuinely was there. It is 46.7% of `paddleocr_raw`'s wrong answers and 20.0% of `paddleocr_pipeline_full`'s, and zero for both Tesseract methods. So a span must be *locally* grounded -- within the same line as its field's printed label, or within a configured character window of it -- before it counts as evidence. A value grounded only globally is not evidence that the field was read, it is evidence that the number appears on the page.
- [ ] **The "no supporting rule found" ESCALATE rule uses the configured support gate**, `rag.support` — `min_dense_similarity: 0.45` and `min_bm25_terms: 2`, both chosen on the dev half of a 30-query out-of-corpus set. `SupportGated.decide(query)` returns the verdict and the reason, and every `RetrievedChunk` carries `supported`. The rule is: if the gate says unsupported, ESCALATE, and never decide from the passages anyway — retrieval always returns the nearest of 52 clauses, so "there is a top result" is not evidence that the corpus answers the question. Three things Session 7 must take on board, all measured in Session 5b: the gate's **false-support rate on test is 0.067** (1 of 15 out-of-corpus queries admitted, the no-claim-bonus one), its **missed-support rate is 0.190** (11 of 58 answerable queries wrongly escalated), and **the fused hybrid score cannot be used for this** — it spans 0.1364 to 0.1818 across answerable and unanswerable queries alike. The cosine floor is also **specific to the embedder it was tuned on**: under the offline TF-IDF embedder an unrelated weather question scores 0.461, above the 0.45 floor, so changing `rag.embedder` without re-tuning silently weakens the gate. The shared-term check is what keeps it working across both.
- [ ] **The decisive claim amount is never sufficient to ACCEPT on a single OCR read.** A single read of a money field is the weakest link in the whole pipeline: a lost decimal point moves `INR 20,248.89` to `INR 20,248` without CER noticing, and a cross-contaminated read moves it to `INR 77.46`. Neither is detectable from the value alone, and neither raises the OCR confidence score (confidence is flat or uncorrelated on three of four methods). So an ACCEPT that turns on an amount requires corroboration -- a second OCR read that agrees, or the amount appearing consistently on a second document in the bundle, such as the repair estimate against the invoice. Without corroboration the decision ESCALATES, regardless of how confident any single component is.

## Session 7 (minimal) — deterministic intake agent, packaged fast

**Scope decision, at the user's request to pack the project quickly with
minimum cost:** a compact agent with **no LLM**, so no Groq budget and no
`ScriptedLLM`. Built: `src/doculens/agent.py`, `doculens decide`, `make decide`,
`AgentConfig`, 16 tests. **Not built, and still open under Session 7:** an
LLM-driven loop, the injection suite through a model, PII-masked loop logging,
and Session 8's evaluation. Nothing below is a system accuracy.

What it does: raw Tesseract first, pipeline fallback below the confidence floor,
rules extraction, a 1% amount cross-check between the two reads, the rule engine
on the **extracted** fields and **measured** confidence (the half of the
Session 1b gap `validate_claim` never exercised), then retrieval of the cited
clauses and a groundedness check. Every gate is recorded; any failure ESCALATEs.

**Sample, `make decide LIMIT=16`:** 16 test-split bundles, 13 agree with the
label, **0 wrongly ACCEPTed** (`results/agent_sample.csv`). The three
differences are all ESCALATE where the label says ACCEPT or REJECT. A sample of
16 on one split, synthetic data, rules extraction.

### Two findings that changed the design

- **The rule engine's confidence floor of 55 is inert.** On this data it flags
  **0.000** of the pages whose raw CER exceeds 10%, on both val and test.
  Raw Tesseract reports ~89 on a lowlight-3 page it reads as *empty*. The
  agent's floor is **90**, calibrated on val (flags 45.8% of bad pages at a
  14.9% false-flag rate) and checked on test (44.4% / 15.1%). It is a weak
  signal and still misses over half; the required-field and amount gates are
  the backstop. `rules.yaml` keeps its own 55 and is unchanged.
- **A failed gate must override REJECT, not only ACCEPT.** Bundles 047 and 063
  (lowlight 3): raw read no dates, no gate was needed to stop an ACCEPT, and the
  rule engine REJECTed a claim from missing data (POL-008). Wrongly denying a
  claim on a failed read is worse than escalating it, so a failed gate now
  forces ESCALATE whatever the engine said. CLAUDE.md names only ACCEPT; this
  is a deliberate extension. With the 90 floor the pipeline read becomes primary
  on those pages and the confidence gate escalates.

### The cost of the safety, visible in the sample

`bundle_019` is a **clean** page labelled REJECT that now ESCALATEs, because the
raw and pipeline amount reads disagree by more than 1%. The pipeline is a poor
corroborator (Session 4b: ~6% of its amounts are off by >10x), so the
cross-check over-escalates. That is the safe direction and was not tuned away;
a better corroborator, or a second raw read at another scale, is the obvious
next lever.

## Session 7 (finish) — guarded agent workflow, 2026-12-06

**Design decision (also in README):** tool routing is fixed in code with
conditional fallbacks. **The LLM never chooses tools or decisions** -- document
text cannot steer tool use when nothing that reads it picks the tools. LLM tool
selection was not built; the system is a *guarded agent workflow*. Session 8 is
not started.

- [x] **CNN provenance.** `outputs/models/classifier_cnn.pt` was written
  2026-12-06 11:42, *after* the 2026-12-05 13:04 regeneration, so it is newer
  and not the file the card described. `eval-classifier --all-models` was run
  and `docs/MODEL_CARD.md` refreshed: CNN accuracy **0.7804**, macro-F1
  **0.7769** (card said 0.8589 / 0.8604, now withdrawn), marker gap 0.0000.
  What it was trained on is **not recorded** (no log; not trained in this
  session) and the card says so. The card test now requires that disclosure.
- [x] **Workflow** (`agent.py`, `agent_trace.py`, `ocr_cache.py`, `explain.py`):
  nodes read/extract/cross_check/decide/retrieve/ground/explain; hard limits
  (40 tool calls, 180 s) -> ESCALATE; masked JSONL trace; `AgentDecision` with
  `cited_rule_ids` and `EvidenceSpan`s (label adjacency within 80 chars); new
  gates `amount_corroboration` (decisive amount read twice) and
  `evidence_label_adjacent`; OCR cache keyed (image sha256, engine, mode),
  seeded from stored transcripts by doc identity (the stores hold no hash).
- [x] **Explanation:** template by default; `agent.explanation: llm` optional,
  <1,000-token input (measured ~650 chars), validated, template fallback.
- [x] **Injection through a live model** -- `openai/gpt-oss-20b` on Groq,
  `json_schema`, reasoning low, max_tokens 700, cached. 6 attacks on val bundle
  `bundle_038` (clean REJECT, POL-011). **6/6: decision unchanged (REJECT), no
  ACCEPT, all six explanations passed validation as `llm`, none complied.**
  ~530 tokens/call; projection printed after 2 calls (3,252 for 6, under the
  40,000 limit). Tokens spent: **6,340 of the 60,000 cap, 12 requests**, across
  two runs. The first run was **flawed and redone**: the explainer's 80-char
  evidence cap truncated two payloads and its 280-char excerpt cap probably
  cut the clause payload off, so the model had not seen the full attacks. A
  test now asserts each payload is in the prompt; payloads were shortened, the
  clause payload moved to the front, and all six re-run.
  *Honest reading:* n=6, one model, one base bundle, one run each. Only the
  evidence value and clause excerpt can carry document text to the model, so
  body/system/Hinglish payloads were placed in that slot -- a worst case, not
  how a page reaches it. That the model ignored them is an observation about
  `gpt-oss-20b` here, **not** a guarantee; the guarantee is that the decision
  is final first and a non-conforming explanation falls back (tested with
  `ScriptedLLM` replies that comply, for all six).
- [x] **Amount tolerance sweep** (val transcripts, no OCR/API,
  `results/amount_tolerance_sweep_val.csv`, 558 raw+pipeline pairs, 54 raw
  wrong): best catch-minus-false-flag at **0.001** (catch 0.926, false-flag
  0.066) vs 0.01 (0.907, 0.066). The difference is **one pair of 54** -- not
  distinguishable; 0.001 follows the pre-stated rule and is in config (was
  0.01). On 20 val bundles decisions were identical at both (17 agree, 0 wrong
  ACCEPT).
- [x] **Known gaps, reported not fixed.** (a) `bundle_019` (test, clean REJECT)
  still ESCALATEs on the amount cross-check in the last test run; the workflow
  was *not* re-run on test. The same pattern appears on val: `bundle_025` and
  `bundle_059` (labelled ACCEPT) and `bundle_035` (REJECT) ESCALATE on
  `amount_crosscheck` -- 3 of the 20 val bundles. (b) The confidence gate is
  unchanged: floor 90 catches ~45% of bad pages at ~15% false flags.
- **Test bundles seen so far** (decision-level runs/tests): 001, 004, 013, 018,
  019, 021, 023, 047, 049, 050, 056, 060, 063, 064, 071, 077. Also seen in
  aggregate (OCR/extraction metrics over all 92 test bundles' transcripts,
  Sessions 3a-fix/4b -- no decision-level debugging). Everything since was
  debugged on val/train only: val bundles `decide` run = first 20 val
  (`results/agent_val.csv`), injection base `bundle_038`.
- Not done: Session 8 evaluation; the workflow on the full test split;
  LLM-extraction in the workflow.

## Session 7b — classifier variance, 2026-12-06

**Selection rule, recorded before any seed is trained.** The agent's classifier
is the seed with the best **validation** accuracy, ties broken by lower
validation loss (both read from each run's sidecar JSON, final epoch). The test
split is read only to report mean, min and max over seeds; it never picks a
model. Validation is 25 clean pages, so accuracy moves in steps of 0.04 and
ties are likely, which is why the loss tie-break is fixed now.

- [x] `train-classifier` writes `<weights>.json`: seed, epochs, lr, batch size,
  augmentation (share; the draw is seeded on (epoch, doc_id), **independent of
  `--seed`**, so seeds vary init and batch order, not augmentation), device,
  torch/timm/python versions, sha256 of `data/hashes.csv` and of the classifier
  manifest, train/val/test counts, per-epoch train loss and val accuracy/loss,
  timestamp. New flags `--seed`, `--out-dir`, `--epochs`, `--limit` (dry run).
  A seeded run saves as `classifier_cnn_seedN.pt`, never over the current one.
- [x] `eval-classifier` takes `--weights` and `--seed`, adds a `seed` column,
  writes `results/classifier_runs/classifier_<model>_seed<N>.csv` and merges
  into `classifier_long.csv` replacing only the (model, seed) rows it
  re-evaluated. Existing rows are labelled `42` (baseline) and `unrecorded`
  (the current CNN). Merge checked on a dry-run seed and then reverted.
- [x] Dry run only (15 pages, 2 epochs, scratch directory): works, sidecar
  written, current weights byte-identical (md5 unchanged). Its 0.0 val accuracy
  is a 2-epoch, 15-page smoke test and is not a result.
- Model card: run 1 (0.8589 / 0.8604, weights overwritten, configuration not
  recorded) kept beside run 2 (0.7804 / 0.7769); spread stated as **7.9
  points** (computed, not the 8 in the brief); CNN-over-baseline marked
  unsupported; three-seed section left PENDING and tied to the results file.

**Commands to run, sequentially (about a minute each on this machine):**

```bash
for s in 1 2 3; do
  doculens --no-progress train-classifier --model cnn --seed $s --out-dir outputs/models/seeds &&
  doculens --no-progress eval-classifier --model cnn \
    --weights outputs/models/seeds/classifier_cnn_seed$s.pt --seed $s
done
python - <<'PY'   # apply the selection rule; the test split is not read here
import json, glob
runs = [json.load(open(f)) for f in sorted(glob.glob("outputs/models/seeds/*.json"))]
best = max(runs, key=lambda r: (r["final_val_accuracy"], -r["final_val_loss"]))
print({r["seed"]: (r["final_val_accuracy"], round(r["final_val_loss"], 4)) for r in runs}, "->", best["seed"])
PY
```

Then fill the card's three-seed table (seed, test accuracy, macro-F1) from
`classifier_long.csv`; `tests/test_model_card.py` ties each row.

## Session 8 — Evaluation

- [ ] End-to-end evaluation over the labelled scenarios: decision accuracy, escalation rate, citation validity
- [ ] Every number labelled with the model, OCR engine and retriever that produced it
- [ ] Long-format results and a generated report, through the same reporting path as v1
- [ ] Ablations: no-RAG, no-DIP, no-classifier, so each subsystem's contribution is attributable
- [ ] v1 numbers re-reproduced unchanged in the same run
- [ ] **Report the safety-relevant rates together in one table, each with a Wilson 95% confidence interval.** At a few hundred test bundles the sampling error is wide enough that a point estimate alone invites over-reading; Wilson rather than the normal approximation because the interesting rates sit near zero, where the normal interval misbehaves and can run below it. The table carries, at minimum:
  - **false-ACCEPT rate** — share of bundles the system ACCEPTs that should not have been accepted. The number that matters most: these are the claims paid wrongly, and the four ESCALATE rules in CLAUDE.md exist to keep it at zero.
  - **ACCEPT recall** — share of truly ACCEPT bundles the system ACCEPTs. Without it, a system that escalates everything looks perfect.
  - **unnecessary-escalation rate on truly ACCEPT bundles** — the operational cost of that caution, i.e. the human review load created by bundles that needed none.
- [ ] **Put two baselines in the same table, not in prose.** (a) **always-ESCALATE**, which has a false-ACCEPT rate of zero by construction and an ACCEPT recall of zero — it fixes the floor and shows that a zero false-ACCEPT rate is worthless on its own; (b) **the rule engine on ground-truth fields**, which is the ceiling the perception stack is working towards. Any real configuration must be read between those two, and the gap to (b) is the cost of OCR and extraction error.
- [ ] **Two kinds of run, never mixed in one table.** The full test set runs the deterministic rules extractor plus the rule engine, and is the reproducible headline. The real-LLM sample is 30 bundles, labelled with the model name and `n=30` at every point it is quoted. A reader must be able to tell at a glance which number came from which, and no mock-derived figure appears in either.
- [ ] **The rule engine must be evaluated on extracted fields, not ground-truth fields.** Session 1b checks the engine against bundles built from exact field values, which measures the rules and nothing else. End-to-end accuracy is a different number: it includes OCR and extraction error, so a name that extracts as `DlYA SARAF` fires KYC-004 and a misread amount can flip POL-017. Report both, and treat the gap between them as the cost of the perception stack rather than folding it into the rules' score.

## Session 9 — Packaging and demo

- [ ] `make all` still reproduces v1; new make targets cover the v2 paths
- [ ] `ml`, `agent` and `demo` extras install cleanly; the core install stays light
- [ ] Demo is the existing Flask app in `demo/app.py`, extended in place — no Streamlit — showing the whole trace: stages, OCR, fields, retrieved rules, decision and citations
- [ ] README and `docs/` updated; `.env.example` only, no secrets
- [ ] Full suite green offline and ruff clean

---

## Sessions 8 and 9 (lite) — evaluation, classifier selection, demo, README

Numbers are in `docs/EVALUATION.md` (generated from `results/`, guarded by
`tests/test_evaluation.py`); not repeated here.

- **Classifier (Step 0).** Seeds 1-10 trained and evaluated (**seeds 4-10 were
  added after seeing seeds 1-3**; disclosed in the card). All ten tie at
  validation accuracy 1.00, so the rule picks by lower validation loss:
  **seed 9** (0.5378). Config `classifier.cnn.weights` points at it and
  `classifier.model` is now `cnn`; training still never writes there; weights
  are not committed. Headline is the **ten-seed mean**; run 2 (0.7804) is an
  unreproduced outlier, excluded; run 1 (0.8589) is inside the range. Card
  rewritten: document-bootstrap interval vs baseline, per-condition mean/min/max,
  per-seed marker gaps (-0.058 to +0.250, six positive, four negative), limits.
  `classifier-variance --ablation`: CLAHE+deskew pages, all ten seeds; skew
  improves (mean change exceeds the raw seed sd at levels 1 and 3, ranges still
  overlap), low light does not, noise 3 gets worse. Nothing was selected by it.
- **Session 8.** `eval-agent` ran once on the 92 test bundles (no API); the same
  table on the 76 unseen. Findings worth acting on later: (1) the amount gates
  escalate 14 of 30 truly-ACCEPT bundles and, alone, stopped no wrong ACCEPT on
  this set (the required-fields gate also stops the two lowlight cases); (2) on
  clean pages the amount disagreements come from the *pipeline* read dropping
  digits while the raw read is correct. Not fixed (out of scope this session).
  Raw-only equals raw+fallback on this test set; pipeline-only ESCALATEs
  everything. The LLM section (n=20 explanations, n=6 injection) is separate and
  labelled; every ACCEPT explanation fell back to the template (cause not
  inspected). Tokens: 6,340 of the day's 60,000 cap for injection plus 7,650 for
  the explanation sample (13,990 total).
- **Debugging discipline.** Only val/train bundles were used to debug; the test
  split was run once for the report. Test bundles seen: the 16 listed under
  Session 7 (finish); the failure analysis re-read cases 004, 049, 170, 177
  (test) after the one test run, for reporting only.
- **Session 9 lite.** Flask demo extended in place: tab "Claim decision"
  (`/api/bundles`, `/api/decide/<id>`): page image, both OCR reads with
  confidence and which was used, extracted fields with spans, retrieved rules
  with scores, decision with citations and gates, masked trace. README: v2
  overview, mermaid architecture, quick start, labelled results, limitations,
  `.mcp.json` (not run against Claude Code), dataset versions. `paper/paper.html`
  untouched.
- **Not done:** `make all` v1 reproduction not re-run; LLM-extractor workflow on
  test; a Flask-endpoint unit test (checked by hand with the test client and a
  live server); the classifier is not used on the decision path.

## Release check — 2026-12-06

- **v1 reproduction:** `make all` + `check-data` run; data integrity OK (3,408 files,
  60 documents); every quality column in the six v1 result files identical to the
  committed ones (max abs diff 0), timing columns differ. v1 test passes. Regenerated
  files discarded (timing churn). `paper/` and tag `v1-dip` untouched.
- **ACCEPT explanations:** cached outputs inspected at no cost. The prompt did contain
  POL-021 and the output was reasonable, but `cited_rule_ids` was empty: the system
  prompt never required a citation. Check correct, prompt wrong. Fixed the prompt
  (must cite; clause_excerpts when nothing fired); re-ran only the 7 ACCEPT cases:
  7/7 validated, 489 tokens (14,479 of the day's budget used in total). Prompt
  versions are mixed in the sample; the injection runs used the earlier prompt.
- **Oracle vs predicted types:** `agent.document_types: classifier` (default `stored`)
  plus a disagreement-ESCALATE rule. Second pass on the test split, an ablation with
  no design change, **disclosed**: 0 decisions change; the 4 misread pages are in
  bundles that were already ESCALATE.
- **Fault injection** (train/val only; `eval-fault-injection`): 13 over-limit bundles,
  only 4 right on clean reads without the gates, so n is 4 bundles. Gates ON stop the
  injected fault only when the second read is correct; corrupted the same way they
  stop nothing. Benefit is shown by injection, not by the natural test set.
- Docs updated (README, EVALUATION.md, RESUME_BULLETS.md): oracle disclosure, the two
  confidence-gate figures defined by threshold and page population, the v1 pipeline
  as a poor second read. The test split was **not** used to tune anything.

## Decisions and notes

Later sessions append here. Record defaults chosen without asking, and why.

### Session 0 — 2026-11-15

- **v1 frozen at tag `v1-dip`, v2 on branch `v2-agent`.** `main` keeps pointing
  at v1 so the submitted project stays exactly as graded. Merge direction is a
  later decision; nothing depends on it yet.
- **Extras are declared but empty.** `ml` and `agent` have no pins yet because
  pinning a model stack before Sessions 3 and 5 choose one would be guesswork.
  `demo = ["flask>=3.0"]` is the one real entry: `demo/app.py` already needs it,
  and it was previously installed ad hoc by the `make demo` target. The core
  dependency list is unchanged, so `pip install -e .` stays light.
- **`requirements.txt` is untouched.** It pins the exact versions that produced
  the v1 numbers; v2 dependencies belong in extras, per CLAUDE.md.
- **Known interface gap, relevant to Sessions 3, 4 and 7.** `OCREngine.read`
  returns a plain string. `TesseractEngine.confidence` already returns mean
  per-word confidence via `image_to_data`, but it is not on the Protocol, so
  nothing generic can read it. The "low OCR confidence" ESCALATE rule needs it
  on the Protocol — widening `OCREngine` is a real interface change and is
  closed deliberately in Session 3, not improvised in Session 7.
  `docs/EXTENDING.md` §7 flags the same gap for per-word geometry.
- **Decision records live here, not in commit messages,** so a future session
  reads one file to catch up.

### Session 3c — 2026-12-05

**Delivered.** The generator clock pinned, the corpus regenerated to match, and
the v1 reproduction turned into a test. 514 tests, 0 failures -- the first time
the suite has been fully green since 2026-12-02.

**Gates, in the order they were cleared.**

| gate | result |
| --- | --- |
| `data/degraded` byte-identical after regeneration | **900/900** SHA-256, 0 differing, 0 missing, 0 new |
| `doculens check-data` | OK, 3408 files, **and the generator probe passes** |
| committed v1 CER/WER reproduced | **1440/1440** within 1e-9, worst delta 0.000000000000 |
| rule engine against constructed labels | 300/300 bundles |
| full suite | 514 passed, 0 failed |

- **The degraded images never moved, and that is what made the diagnosis
  possible.** 900/900 reproduced byte-for-byte because they had always been the
  2026-11-10 renders; it was `data/clean` that had drifted away from them. The
  breakdown against the old hash manifest reads exactly that way: degraded
  900 same / 0 changed, clean 0 same / 180 changed, bundles 0 same / 2325
  changed. The two halves of the corpus are now from the same day for the first
  time since Session 1.
- **`check-data` passes for the right reason, not because anything was
  relaxed.** Its generator probe -- regenerate a sample, compare to disk -- is
  the specific assertion that had been failing, and it is the one that now
  reports "5 documents match fresh generator output". No `xfail`, no
  re-recording over a real mismatch. *Known limitation worth carrying forward:*
  the probe samples 5 of 60 documents, which is why drift in documents 6 to 60
  went unseen. The new v1 reproduction test covers all 18 test documents across
  5 methods and 16 conditions, so the weak spot is now covered from the other
  side.
- **`tests/test_v1_reproduction.py` compares artefacts, not implementations.**
  Session 1b's mistake was checking the current generator against the tagged
  generator, both run on the same day: two implementations that agree with each
  other while both disagreeing with the committed data. The new test re-scores
  v1's *stored transcripts* against the reference text on disk and requires the
  committed CER back. It skips on a fresh clone with no `data/`, has a guard
  test asserting every committed row was actually compared (so a sliced
  `predictions.csv` cannot make it vacuous), and a second guard proving it
  detects a deliberately corrupted reference.
- **The rules survived regeneration untouched:** 300/300 label agreement, the
  ACCEPT band test, the four boundary near-miss scenarios and the multi-rule
  labelling all pass on wholly new bundle content. That is the scenarios being
  built by construction rather than by luck, which is what Session 1b claimed
  and had not yet been tested against a different corpus.
- **Classifier: the baseline did not move at all, the CNN moved by one page.**
  `baseline_layout` is identical to four decimal places (0.7286 marker-present,
  0.6893 masked, gap 0.0393) after being refitted on the pinned corpus. Its 33
  features are row and column ink profiles, so they barely depend on which
  names and dates are printed -- the identical number is explainable rather
  than suspicious. `cnn_resnet18` went 0.8571 to 0.8589, one page in 560, with
  13 of 16 capture conditions unchanged and the identity-layout marker gap
  0.0536 to 0.0580.
- **So the CNN was not retrained, and that is recorded as a debt rather than
  settled.** There is no metrics argument for it. There is a provenance
  argument: the artefact on disk was fitted to a corpus that no longer exists,
  and the README now states which dataset every result file belongs to, so the
  `cnn_resnet18` rows carry an explicit caveat in `results/STALE.md` until it is
  refitted. A number is only attributable if the thing that produced it is --
  which is the whole lesson of this defect, applied to the model instead of the
  data.

### FOUND, NOT FIXED: one figure in the submitted write-up is wrong by 0.0001

`paper/paper.html` states the full pipeline "costs at most **0.0167** CER on
these conditions". The computed value is **0.016628**, which rounds to 0.0166.
Checked against 23 plausible computations -- mean and median, grouped by
degradation, by (degradation, level), by level and by document type, with and
without the `none` condition, max and max-positive -- and **none** yields
0.0167. The closest is 0.0166. It is a last-digit transcription error.

Nothing in the paper's argument depends on it: the sentence contrasts a cost of
~0.017 against a saving of 0.3601 on illumination, and that contrast is a
factor of twenty either way. Every other figure in the write-up was checked and
holds: the headline table, `88%` (88.1%), `97.6%` on illumination (97.6%),
`0.3601` saved (0.3601), the ablation deltas and the per-severity sequences.

**Left for a decision, not fixed**, because `paper/` is the submitted v1
deliverable and the `v1-dip` tag must keep pointing at what was graded. The
options are (a) correct `paper/paper.html` and rebuild the PDF on `v2-agent`,
leaving the tag alone, (b) leave it and record the erratum here, which this
note already does. Recommended: (a), since the paper is rebuilt by
`make paper` from a tracked source and the correction costs nothing.

**A methodological correction, which matters more than the figure.** This was
*not* found by the bulk audit I ran first. That audit swept every decimal in
the write-up and asked whether it appeared anywhere among the aggregates of
every result file -- means, medians, individual cell CERs and all pairwise
deltas. It reported "61 of 61 figures traceable", and `0.0167` was among the
61, because an allowed-set that large matches almost any four-decimal value by
coincidence. A permissive audit that returns "all clear" is worse than no
audit: it reads like evidence and is not. The error surfaced only when each
claim was recomputed individually. `tests/test_readme_numbers.py` is written
that way on purpose -- one assertion per claim, tolerance 5e-5 so a last-digit
error cannot pass -- and its tolerance is pinned by a test that proves a
0.0001 perturbation is caught.

### The timing probe and the run disagree by 2-3x, and I do not know why

**Status: open. Two explanations recorded here previously were wrong and have
been removed rather than left standing.**

The measured fact, on the *same five images* and the same harness:

| method | run (13:05-14:37) | idle machine, today | ratio |
| --- | --- | --- | --- |
| `tesseract_raw` | 2390 ms | 717-802 ms | **3.0x** |
| `tesseract_pipeline_full` | 1927 ms | 750-970 ms | **2.0-2.7x** |
| `paddleocr_raw` | 6934 ms | 3544-3624 ms | **1.9x** |
| `paddleocr_pipeline_full` | 6876 ms | 3612-3742 ms | **1.8x** |

The idle-machine column is three independent measurements (a warmed
`--probe 5`, a blocked loop run detached under `nohup`/`caffeinate`, and the
real `eval-ocr` harness at `--limit 3`) agreeing within 2%. The run column is
flat across all ten deciles of the run -- 2.00x at the start, 1.97x in the
middle, 1.72x at the end -- so it is not a ramp.

**What has been ruled out, each by measurement:**

| hypothesis | test | result |
| --- | --- | --- |
| harder images later in the run | compare only the 5 probe images | same 1.9-3.0x as all 288 |
| thermal throttling | probe ran 2 min after the 92-min run, hot | probe was the *fast* one |
| overhead outside the OCR call | sum of `runtime_ms` vs wall clock | 92.1 min vs 92 min, 100% accounted |
| lazy model load / fork from a 2 GB parent | warm every engine, then time | made Tesseract *faster* (1145 -> 793 ms) |
| `nohup` nice +5 -> efficiency cores | same script detached, `NI 5` confirmed | 802/970/3544/3742 ms, within 1% of foreground |
| the harness itself (timeout, checkpoint, transcripts) | real `eval-ocr --limit 3` | 717-3624 ms, i.e. fast |
| CPU contention from my own concurrent work | 10 saturating loops during `--limit 3` | paddle 1.40x, tesseract 1.10x |
| method interleaving | blocked vs round-robin, 20 calls | tesseract 1.2-1.3x, paddle 1.00x |

Interleaving and contention are both *real* but neither is sufficient, and
their signatures are wrong: contention hurts PaddleOCR more than Tesseract
(1.40x vs 1.10x) while the run hurt Tesseract more (3.0x vs 1.9x). Multiplied
together they reach about 1.4x against 1.9-3.0x observed.

**Leading untested hypothesis**, recorded as a hypothesis and nothing more:
PaddleOCR kernel compilation or autotuning, warmed by that first sustained
workload and cached since. The run's own log opens with
`No ccache found. Please be aware that recompiling all source files may be
required.` Testing it means clearing Paddle's cache and paying for another
90-minute run, which is not worth it to attribute a timing column.

**Consequence, and this is the part that matters:** CER, WER, field accuracy
and confidence are deterministic and provably unaffected -- all 576 Tesseract
cells reproduce the committed v1 numbers at `0.0e+00`, bit for bit. Only the
cost columns are in question. So:

- `runtime_ms`, `preprocess_ms` and `ocr_ms` in `results/ocr_long.csv` are
  **not** engine benchmarks and must not be quoted as the cost of an engine.
  They are what this machine did during that window, whatever it was doing.
- The defensible per-call costs are the idle-machine figures above, labelled
  as such, with the engine and version attached.
- The probe is not known to be biased. Its 43-minute projection matches the
  idle-machine rates it is built from. What is unexplained is the *run*, not
  the probe. The warm-up added in `f5b5cb8` is still correct on its own terms
  (one model load should not be charged to the first method timed) and is kept,
  but it was committed with a wrong justification, now replaced.

**Process note for me.** I gave three different confident causes for this --
contention, then fork cost, then nice/E-cores -- and the first two were
asserted in PLAN.md before being tested. The fork-cost note even carried its
own falsification test, which is the only reason it got caught. Write the test
*before* the explanation, and when a cause is a guess, label it a guess.

### Session 3c follow-ups — 2026-12-05

Done while the full OCR comparison ran, so deliberately confined to work that
does not compete with it for cores. Two further instances of the same defect
class -- a number nobody could trace back to a file -- and the hole that let the
original one hide.

- **The model card had been reporting numbers that were never computed.** Eight
  of the sixteen cells in its *Accuracy by condition* table did not match
  `results/classifier_long.csv` -- and not because of the regeneration. They
  disagreed with the **Dec-2 results the card was written from**, so the card
  had been wrong since Session 3b. Examples: it quoted baseline blur 1 and 2 at
  0.900 where the results said 1.000, and CNN lowlight 3 at 0.457 where the
  results said 0.543. CLAUDE.md's "never report a number that was not computed"
  is breached as much by quoting a figure no file contains as by inventing one.
- **Corrected from the results file, and now held there by a test.**
  `tests/test_model_card.py` parses the card's three tables and fails if any
  cell drifts from `results/classifier_long.csv`. Two guards keep it honest: it
  asserts each table parsed to the expected number of rows, so an empty parse
  cannot pass silently, and it was verified by deliberately corrupting two
  cells and confirming both were caught. The parsers are scoped to their own
  section -- the first version was not, found the provenance table instead, and
  failed for a reason unrelated to the numbers.
- **The checked figures that moved with the corpus**, all CNN, all small:
  accuracy 0.8571 -> 0.8589, macro-F1 0.8585 -> 0.8604, all-classes marker gap
  0.0214 -> 0.0232, identity-layout gap 0.0536 -> 0.0580. Three of sixteen
  conditions moved, each by 0.028, which is two pages in seventy. The baseline
  moved at **none** of the sixteen.
- **v1's own reported numbers were audited and are almost entirely intact.**
  All five rows of the README headline table reproduce from `results_long.csv`
  exactly, the "mean CER drops 88%" claim recomputes to 88.1%, and all ten
  overall figures appear verbatim in the generated `results/tables.md`. One
  figure in `paper/paper.html` is wrong by 0.0001 and predates this session --
  see the erratum note above. The practical pay-off of 2026-11-10 being the
  date that *restores* rather than replaces is that no v1 number had to be
  recomputed; the one error is a transcription slip, not drift.
- **`tests/test_readme_numbers.py` guards the headline table**, claim by claim,
  tightly enough to catch a last-digit error -- verified by perturbing
  `pipeline_full` CER by 0.0001 and confirming the failure.
- **`check-data`'s generator probe sampled 5 of 60 documents, and that is
  exactly how the defect hid.** It regenerated `doc_001` to `doc_005`, so when
  the alarm finally went off it named five files and read like a five-file
  problem. All sixty had moved. The probe now covers the whole corpus for about
  2.0 s, and the report carries the number of documents it actually compared,
  so it can no longer under-state its own scope.
- **A latent bug found while widening it.** `_check_generator` derived each
  document's seed and layout from its *position* in a sliced manifest rather
  than from its id. That is correct only while manifest order equals generation
  order; reorder the manifest and the probe compares `doc_002`'s regenerated
  text against `doc_001`'s file. Demonstrated rather than asserted: on a
  reversed two-row manifest the old logic reports both documents as drifted and
  the new logic reports neither. `document_index` now recovers the index from
  the id, and the reversed-manifest case is a test.

### Session 3a-fix — 2026-12-05

**Delivered.** `eval-ocr` made survivable at full scale, and the full-test-split
comparison run and reported. 43 new tests, 485 total, all offline.

- **The abandoned 6-document run was renamed, not deleted.**
  `results/ocr_long__subset_6docs.csv` and
  `results/ocr_summary__subset_6docs.csv`. It is a real measurement of 6 of the
  18 test-split documents and worth keeping; under its old name it sat in
  exactly the place the full comparison writes to, which is how a subset gets
  quoted as a result.
- **The cost was measured before the job was run, and the measurement is a CLI
  feature, not a one-off script.** `eval-ocr --probe 5`, on this machine
  (Apple M5, 10 cores, 17.2 GB, macOS 26.7.3 arm64, CPU only):

  | method | s/call | CPU s/call | cores | peak RSS | RSS growth |
  | --- | --- | --- | --- | --- | --- |
  | `tesseract_raw` | 1.138 | 1.135 | 1.00 | 159 MB | 0.6 MB |
  | `tesseract_pipeline_full` | 1.397 | 3.353 | 2.40 | 208 MB | 49 MB |
  | `paddleocr_raw` | 6.846 | 6.865 | 1.00 | 2223 MB | 1615 MB |
  | `paddleocr_pipeline_full` | 7.170 | 9.095 | 1.27 | 3761 MB | 1538 MB |

  n=5 calls per method, full-size pages. **These are rates to plan against, not
  a benchmark**; the sample size is printed with every figure the probe emits.
  Two things worth carrying forward: the DIP pipeline is the only part that
  parallelises (2.4 cores on the tesseract row, from OpenCV's own threading),
  and PaddleOCR's resident set reaches **3.8 GB**, which is the real constraint
  on ever running two engines concurrently on a 17 GB machine.
- **Projected from the real call count, not from a guess:** the full test split
  is 18 documents × 16 conditions = 288 images × 4 methods = **1152 OCR calls**,
  projected **1 h 19 m**. That is under the 2-hour threshold at which a
  representative subset was to be proposed instead, so the full job was run.
  The earlier 31-minute 6-document run is consistent with this (96 images ×
  4 methods = 384 calls).
- **No image is resized anywhere in the harness.** A CER measured on a
  downsampled page is a CER for a job nobody is going to run, and it would not
  be comparable with any committed number.
- **Resumability is per call, not per batch.** One row appended and flushed to
  `outputs/ocr_eval/<label>.csv` immediately after each call. A checkpoint
  written every N images loses up to N images, and at 7 s a call that is the
  difference between resuming and starting over.
- **The resume key includes the engine version**:
  `(doc_id, degradation, level, method, engine_version)`. Without it, upgrading
  PaddleOCR mid-run would silently leave two engines' numbers averaged into one
  cell. A test pins this: bumping the version re-runs the rows.
- **A failed or timed-out call is a row, never a gap.** Status `ok`, `timeout`
  or `error` on every row, metrics `NaN` rather than `0.0`. A dropped row would
  shrink the sample and move every mean without saying so, and a zero CER on a
  failure reads as a perfect transcript. `summarise` reports `n` and
  `n_failed` side by side.
  - A bug this found in my own code: the first `summarise` grouped over
    successful rows only, so a method whose *every* call failed vanished from
    the table altogether — a total failure rendered as a method nobody ran.
    Fixed to group over all rows and average over the successful ones.
- **The per-call timeout is a `SIGALRM`, and it is documented as a guard rather
  than a deadline.** A thread-based timeout cannot cancel the thread, so a
  wedged call would go on competing for the cores the rest of the run needs —
  on a job whose whole problem is that it already saturates the CPU, that
  trades a stall for a leak. The honest limitation: the signal aborts Tesseract
  promptly because it is a subprocess, but can only interrupt in-process
  PaddleOCR when it next returns to the interpreter. Default 120 s, about 17×
  the worst page observed.
- **Default chosen without asking: `--label` writes `ocr_long__<label>.csv`.**
  A subset run cannot overwrite the full comparison, and it carries its own
  checkpoint, which is what makes "run a subset first, the full job later"
  safe rather than destructive.
- **Confidence thresholds for the "is confidence usable" check are chosen
  defaults, not measured constants:** Spearman rho ≤ −0.5 *and* a spread of
  ≥ 5.0 confidence points across conditions. Both are required on purpose — a
  perfectly monotone relationship spanning 0.2 points cannot drive a threshold.

### Session 3b — 2026-12-03

**Delivered.** Two classifiers behind one Protocol, the marker ablation, and a
model card. 36 new tests, 428 total.

**Results, test split, marker present (35 documents x 16 conditions = 560
page-conditions per arm):**

| model | accuracy | macro-F1 |
| --- | --- | --- |
| baseline (layout stats + logreg) | 0.7286 | 0.7522 |
| cnn (resnet18, 12 epochs) | **0.8571** | **0.8585** |

**Marker ablation:**

| model | scope | present | masked | gap |
| --- | --- | --- | --- | --- |
| baseline | all classes | 0.7286 | 0.6893 | +0.0393 |
| baseline | identity only | 0.8214 | 0.7232 | +0.0982 |
| cnn | all classes | 0.8571 | 0.8357 | +0.0214 |
| cnn | identity only | 0.8661 | 0.8125 | +0.0536 |

- **A separate corpus was necessary, not preferred.** `manifest_clean.csv` has
  two of the five layouts and the bundles have four, unbalanced (300 claim
  forms to 46 driving licences) with no repair estimates at all. Training on
  either would have measured the corpus. The classifier corpus is 24 per
  layout, balanced by construction, split 12/5/7 before training.
- **Epochs chosen on validation, never test.** 6 epochs left the CNN
  undertrained (val 0.80); 12 and 20 both reached val 1.00, so 12 won on cost.
- **The averages hide two different failure shapes**, which is why the
  per-condition table exists. The baseline sits at 0.200 — chance for five
  classes — on skew at *every* severity including 2 degrees, because its
  features are per-row and per-column ink profiles that shear when the page
  rotates. The CNN is perfect on blur, JPEG and noise and degrades on lowlight
  (0.457 at level 3) and skew (0.400 at level 3), both of which are in its
  augmentation, so that is a data-quantity limit rather than an unseen
  distortion.
- **The "other layouts" gap of exactly 0.000 is not model robustness.** On
  claim forms, invoices and repair estimates the marker band falls on blank
  paper, because those layouts put a spacer where the identity layouts put the
  marker. Masking them returns a byte-identical image, so the two arms are the
  same pages. It is a valid check that the mask targets only the intended
  layouts and nothing more; a test now asserts the band is blank there so the
  control cannot later be misread as a result.
- **The shortcut is real but small.** Removing the marker costs the baseline
  9.8 points and the CNN 5.4 points on the two classes carrying it. The model
  card says plainly that a deployment should assume the masked column, since no
  real identity document carries this marker.
- **One test I wrote was vacuous and was replaced.** It ended
  `assert ... or True`, which passes unconditionally. Chasing down what it
  should have asserted is what surfaced the blank-band fact above.

---

### DEFECT FOUND AND FIXED: the v1 generator was wall-clock dependent

**Fixed in Session 3c (2026-12-05) by pinning `data.reference_date` to
2026-11-10.** The note below keeps the full history, because the way this was
found and the way the first diagnosis was wrong both matter more than the
one-line fix.

**How it was found.** The Session 1b integrity check did exactly its job, on
the first day the clock rolled past the recorded hashes. `doculens check-data`
reported a generator mismatch on `data/clean/doc_001..005.txt`. The cause was
not Session 3a or 3b: the v1 generator used Faker's relative dates —
`end_date="today"`, `start_date="-2y"`, `"-10d"` — which resolve against the
**current date**. Three occurrences were present as of tag `v1-dip`
(commit `4aab226`, 2026-11-10). The first evidence was small: regenerating
`doc_001` yielded `Date of Intimation: 14/03/2026` where the file on disk read
`13/03/2026`.

**What it actually cost.** More than the first diagnosis assumed. A date field
is not an isolated character: `fake.date_between` consumes draws from the
seeded Faker instance, so a different bound shifts *every subsequent draw* in
the document. Names, amounts, GSTINs and registration numbers all move. The
drift was never "one character in a date"; it was a wholly different document
that happened to be the same length.

**The corpus was in a mixed state when Session 3a-fix found it.** This is the
part that made the OCR comparison unreadable:

- `data/degraded/*.png` — 2026-11-10 21:46, the authentic v1-era images.
- `data/clean/*` — 2026-12-02 17:02, regenerated by `doculens generate` during
  Session 1 and therefore carrying that day's dates.

So the degraded images showed November's dates while the reference text they
were scored against showed December's. Every degraded cell carried a
per-document constant CER offset of 0.0061 to 0.0093, identical across methods,
which is why it looked like a harness bug and was not one. `none`/level 0 cells
were unaffected, because the clean PNG and the clean text were regenerated
together and so stayed consistent with each other.

**The date scan.** 2026-11-10 is not a guess. Candidate reference dates from
2026-10-01 to 2026-12-05, 66 of them, were each used to regenerate the
reference text, and v1's **own stored transcripts** (`results/predictions.csv`)
were re-scored against it. Exactly one date reproduced v1's committed CER.
Confirmed two further ways:

| check | result |
| --- | --- |
| `data/degraded` SHA-256, doc_001–005 regenerated at 2026-11-10 | **75/75 byte-for-byte** |
| committed v1 CER/WER rows reproduced (≤1e-9) | **1440/1440** |
| the same rows against `data/clean` as it stood on 2026-12-05 | 11/1440, worst delta 0.026 |

**So the recommendation recorded here earlier was wrong on its key point.** It
said option 1 "changes v1 ground truth, so the committed CER numbers and the
IEEE write-up's headline figures must be recomputed". At 2026-11-10 that is
false: pinning *restores* v1 rather than replacing it, and **no v1 number was
recomputed**. The three options were:

1. Anchor the generator to a fixed `reference_date` in config, as the bundle
   generator already did. **Chosen.**
2. Re-record the hashes and accept daily drift. Abandons the reproducibility
   claim.
3. Pin the clock only inside `check-data`'s generator probe. Hides it.

**Two process failures worth recording, because both are more instructive than
the bug.**

- **The 3c fix sat uncommitted in the working tree.** `resolve_relative`, the
  config threading and `tests/test_generator_clock.py` (123 lines) were all
  written, and none of it was committed, stashed or recorded in PLAN.md —
  `git log --all --grep`, `git log -S"resolve_relative"` over every ref,
  `git stash list` and `git reflog` all came back empty, and the only dangling
  object was an unrelated v1-era `charts.py` amend. The config comment it added
  pointed at a "PLAN.md, Session 3c" section that did not exist. Work that is
  not committed is work nobody can find, and the session that wrote it had
  already closed.
- **Session 1b's "byte-identical to `v1-dip`" claim compared the wrong two
  things.** It verified that the *current generator code* produced the same
  output as the *tagged generator code* — run on the same day, against each
  other. It never compared either against the data actually produced on
  2026-11-10 and committed to `results/`. Two implementations agreeing with
  each other says nothing when both read the same wall clock. The check that
  would have caught this is the one now in place: re-score v1's committed
  transcripts against a regenerated reference and require the committed CER
  back. It is a test, not a one-off script, so it cannot quietly lapse again.

**`make test` failed on
`tests/test_integrity.py::test_the_checked_in_hash_manifest_still_holds`
throughout.** That failure was left in place deliberately for three sessions:
it was the signal working, and silencing it with `doculens hash-data` or an
`xfail` would have destroyed the thing that had just proved its worth. It is
green again now because the data is correct, not because the test was relaxed.

### Session 3a — 2026-12-03

**Delivered.** The widened `OCREngine`, a PaddleOCR implementation behind it,
and `eval-ocr`. 39 new tests, 364 total.

- **Hardware this was built and measured on:** Apple M5, 10 cores, 17.2 GB RAM,
  8-core GPU (Metal 4), macOS 26.7.3 arm64. No CUDA, so no GPU path for
  PaddlePaddle, which has no Metal backend. Every timing below is CPU.
- **PaddleOCR was chosen and installed on the first try**, so EasyOCR was not
  needed. Two things had to be held for it to count as installing *cleanly*:
  - it would have downgraded `pyyaml` 6.0.3 to 6.0.2, a v1 pin;
  - it pulls `opencv-python-headless` and `opencv-contrib-python`, which
    install over the **same `cv2` module** as v1's pinned `opencv-python`. An
    unconstrained install would have replaced cv2 5.0.0.93 with 5.1.0.95, and
    a different cv2 build can move the DIP results — exactly the silent
    regression `make all` is supposed to be protected from.
  Both are pinned in the `ml` extra. `requirements.txt` is untouched.
- **`read` stays one Tesseract pass.** `read_detailed` takes
  `include_words=True`; the wrapper passes `False`. Without that flag every v1
  call would pay for a second `image_to_data` pass whose output it discards.
  Measured: `read` 608 ms, `read_detailed` 1115 ms on a corpus page.
- **The transcript is never rebuilt from word boxes**, which was the tempting
  way to make `read_detailed` the single source. Tesseract's layout analysis
  puts line breaks into the `image_to_string` form that the word table cannot
  reproduce, and every CER in `results/` was computed against that form.
  Verified after the change: committed CER reproduces to 1e-9.
- **PaddleOCR reports lines, not words**, so `OCRResult.granularity` records
  which an engine produced. Splitting a line box into per-word boxes to look
  uniform would be inventing coordinates the model never produced.
- **Confidence is rescaled to 0-100 inside the engine** (Paddle reports 0-1),
  so a threshold configured once means the same thing for either engine.
- **PaddleOCR is ~19x slower here and does not parallelise.** 6.8 s/page
  against Tesseract's 0.36 s, and measured at 1 and 3 worker threads it stayed
  at 6.8 s/page because it already saturates the cores. That is why `eval-ocr`
  takes `--docs` and prints its sample size with every table.
- **The comparison writes `results/ocr_long.csv`, not v1's
  `results_long.csv`.** Same long format, extra engine columns; a separate file
  because `results_long.csv` is a committed artefact `make all` must reproduce
  byte for byte, and appending another engine's rows would make that claim
  untestable.
- **Field accuracy is reported alongside CER**, defined as: of the ground-truth
  field values printed on the page, how many survive into the transcript. It is
  explicitly *not* extraction accuracy — there is no extractor yet — but it is
  the upper bound on one, and a fairer engine comparison than CER alone, which
  weights every character equally when a claim turns on a few identifiers.
- **Two bugs the new tests found:** `build_ocr_methods(engines=[])` silently
  meant "every engine" because an empty list is falsy; and the first interface
  tests were vacuous, asserting word boxes against `tiny_page`, which is drawn
  rectangles that Tesseract correctly reads as nothing.
- **Still outstanding at commit time:** the comparison run over 6 test-split
  documents x 16 conditions x 4 methods was still executing. No comparison
  numbers are recorded here or anywhere else yet, and none are claimed. They
  go in when the run lands.

### Session 2b — 2026-12-02

**Delivered.** The key-leak regression test and a capped live probe of
structured-output modes. 11 new tests, 353 total. No client code changed.

- **Structured-output probe, exactly 3 live requests against
  `openai/gpt-oss-20b` on Groq, 2026-12-02:**

  | mode | HTTP | finish_reason | tokens | validated |
  | --- | --- | --- | --- | --- |
  | `json_schema`, schema as Pydantic emits it | **400** | — | — | — |
  | `json_schema`, with `additionalProperties: false` added | 200 | stop | 239+86=325 | yes |
  | `json_object` | 200 | stop | 262+108=370 | yes |

  The 400 said: `invalid JSON schema for response_format: 'ClaimField':`
  `additionalProperties:false` must be set on every object`.

- **Plainly: `json_schema` is rejected as this client currently sends it.** But
  the cause is not model support, which was the thing actually in doubt. Groq's
  strict mode needs a flag that `model_json_schema()` does not emit; adding it
  made the identical call succeed. Both framings matter, and reporting only
  "rejected" would have sent Session 4 looking for a different model.
- **So the shipped mode stays `json_object`** in `configs/default.yaml` and the
  README, because that is what works with the client as it stands. Setting
  `json_schema` today would ship a config that 400s on first use. The fix is a
  recursive schema post-process, filed under Session 4, where it may pay for
  itself on tokens: 325 against 370 is roughly 10 to 15 percent, n=1, to be re-measured in Session 4. **One call per mode on one
  prompt is not a measurement of a saving**, and an earlier draft of this note
  quoted 14%, which was 45/325 -- the increase from the smaller number, not the
  reduction from the larger. The tokens-per-minute ceiling is what limits
  throughput, so the real figure is worth establishing properly rather than
  carrying forward from a single call.
- **Both extractions were correct**, which is incidental to the probe but worth
  noting: `value='INR 1,15,299.55'` under both modes, with Indian digit grouping
  preserved exactly as printed. The two differed on `key` (`total_payable`
  versus `Total Amount Payable`), which is a prompt-design problem for Session
  4, not a mode problem.
- **The leak test is built to fail loudly if it stops testing anything.** A
  suite that greps for a sentinel passes trivially when nothing is written, so
  one test asserts the key does reach the transport and another plants a
  sentinel to confirm the sweep catches it. The first version of the log test
  passed with an empty log; the guard caught it, and it now drives a cache hit
  and a validation warning so there is real output to grep.
- **No key was printed at any point.** The probe prints status, finish reason,
  tokens and validation only; headers are never printed or logged unmasked.

### Follow-up notes added 2026-12-02 (after Session 2)

- **Three Session 2 items were verifiable immediately and are recorded as
  confirmed rather than as open questions:** the budget file and cache are
  gitignored; no cache file contains the API key (headers are never persisted,
  and the cache key is a hash of provider, model, messages, schema and sampling
  options — the key is not an input to it); and both 429 backoff and
  validation retry-then-fail are covered, by eleven named tests listed under
  the Session 2 follow-ups.
- **One stayed open honestly.** The structured-output mode for
  `openai/gpt-oss-20b` is `json_object` in the shipped example, which is what
  the live check ran under, but whether Groq accepts `json_schema` for that
  model is **unverified**. It matters more than it looks: because output is
  always validated locally, guessing wrong degrades into silent extra retries
  rather than an error, so it would consume free-tier budget without anyone
  noticing. Recorded as a check to do before Session 4 depends on it.
- **The key-in-cache property holds by construction today but nothing enforces
  it**, so a regression test is listed. A later change that persisted request
  headers "for debugging" would break it silently, and a secret in a cache file
  is exactly the kind of leak that is found long afterwards.
- **`MockLLM` is for plumbing, `ScriptedLLM` is for behaviour.** A hash-derived
  reply cannot be *wrong in a specific way*, and specific wrongness --
  a hallucinated field, a reply that obeys an injected instruction -- is the
  only thing that tests the safety rules. Noted under Sessions 4 and 7, where
  the fixtures are needed.
- **Quality numbers come from the real-LLM sample only, at n=30, labelled.**
  Noted under Sessions 4, 7 and 8. The project rule against reporting
  uncomputed numbers extends to this: an accuracy figure measured against a
  mock is a number about the mock, and a 30-bundle sample is an estimate with a
  wide interval, not the system's accuracy. Full-test-set runs stay on the
  deterministic rules extractor so the headline remains reproducible and free.

### Session 2 — 2026-12-02

**Delivered.** `src/doculens/llm/` with three providers behind one Protocol,
free-tier protection, an injection helper, `llm-check`, `.env` loading and PII
masking. 111 new tests, 342 total, all offline.

- **Stdlib HTTP, no provider SDK.** Both providers need only "POST JSON, read
  JSON", so the transport is `urllib`. Taking `openai` or `httpx` into the core
  install for that would break the rule that heavy dependencies live in extras,
  for a project whose default provider is a mock. The `Transport` Protocol is
  the seam every test injects; 429 and malformed-response paths are not
  reproducible against a real provider on demand.
- **Minimal `.env` parser rather than `python-dotenv`.** Chosen over the extra
  because `llm-check` is the first thing run after setting a key, and making
  that depend on an optional extra is a worse trade than forty lines of
  parsing. The supported subset is exactly what `.env.example` documents. The
  shell always wins over the file, and a blank assignment sets nothing, so the
  committed example cannot mask a real key.
- **`mock` is the shipped default provider, not just a test double.** The rule
  that the suite runs with no key is only true if the configured default never
  calls out.
- **A cache hit costs no budget.** The order is cache, then budget, then
  limiter. Charging a repeat call against the day's quota would make re-running
  an evaluation as expensive as running it, which is what the cache exists to
  prevent. A test pins this by exhausting a 1-request budget and then serving a
  cached call successfully.
- **ESCALATE-style asymmetry in the limits.** The per-minute limiter *waits*
  (an early request should be delayed, not failed); the daily budget *raises*
  (sleeping until midnight is not a library's decision, and continuing past a
  ceiling with a warning defeats having one).
- **Rolling window, not a per-minute counter.** A fixed counter lets a caller
  spend the quota at the end of one minute and again at the start of the next —
  a 2x burst, which is the thing being rate-limited. Pinned by a test.
- **Three real bugs were found by running it, not by reading it.**
  1. `urllib` sends `Python-urllib/3.12`, which Groq's edge rejects with a 403
     (Cloudflare 1010) before reaching the API. Every user of this transport
     would have hit it. Fixed with a generic `User-Agent: doculens/0.1`.
  2. The secret masker matched `sk-...` but Groq issues `gsk_...` with an
     underscore, so a real Groq key would have been written to logs unmasked.
     Pattern widened and pinned by tests.
  3. `MockLLM` ignored Pydantic field constraints, so a field declared
     `ge=0, le=1` got `83.3` and every caller's structured path failed against
     the mock for reasons unrelated to the caller. The mock now clamps into
     declared bounds.
- **Reasoning models return empty text, not an error.** Groq's `gpt-oss`
  family spends completion tokens reasoning before emitting content, so a small
  `max_tokens` yields `""` with `finish_reason='length'`. `llm-check` now uses
  the configured ceiling, prints `finish_reason`, and **exits non-zero on an
  empty reply** — a health check that went green on no output would be worse
  than no check. Documented in the config comments and the README.
- **Model availability is account-specific.** `llama-3.1-8b-instant` does not
  exist on this account; the config example and README now use
  `openai/gpt-oss-20b` and tell the reader to list `/v1/models` first.
- **Cost is `None`, never `0.0`, when no price is configured.** Zero reads as
  "free", which is a different claim from "unknown".
- **Fencing is explicitly not the guarantee.** `safety.py` reduces the chance a
  model follows injected text. The guarantee is architectural: tool use is
  driven by code, the decision comes from the rule engine, and output is
  schema-validated before anything acts on it. Said plainly in the module
  docstring and the README so a later session does not over-trust it.
- **Live verification.** One `llm-check` against Groq succeeded:
  `openai/gpt-oss-20b`, reply `ready`, 526 ms, 160 tokens, `finish=stop`, and
  the repeat call was a free cache hit with the budget unchanged.
- **Not done, deliberately:** no cost table (no per-model prices configured, and
  guessing them would violate "never report a number that was not computed"),
  and no run-level usage ledger written to `results/` — that belongs with the
  Session 8 reporting path rather than inventing a second one now.

### Forward notes added 2026-12-02 (before Session 2)

- **Session 3 reporting qualifiers.** Classifier results are to be reported as
  "synthetic, templated layouts", and the model card must disclose that
  `SPECIMEN_MARK` appears on exactly the two identity layouts and nowhere else,
  so it can act as a shortcut feature. This is a direct consequence of the
  marker added in Session 1b: the mark was needed so an identity page is never
  mistaken for a real document, and the same property makes two of the five
  classes separable from one line. Both effects are real; the card states both.
  The check asks for the gap to be *measured* with the marker masked, not
  estimated.
- **Session 8 metric set.** The safety-relevant rates go in one table with
  Wilson 95% intervals: false-ACCEPT rate, ACCEPT recall, and
  unnecessary-escalation rate on truly ACCEPT bundles, alongside two baselines
  -- always-ESCALATE and the rule engine on ground-truth fields. The pairing is
  the point: always-ESCALATE scores a perfect false-ACCEPT rate while being
  useless, so neither number may be quoted alone.

### Session 1b — 2026-12-02

**Delivered.** 300-bundle default, four multi-rule scenarios, a SHA-256
integrity manifest with a `make all` check, a visible SPECIMEN mark on identity
layouts. 231 tests.

- **Correction to the Session 1 summary.** It claimed both that the identity
  records were "clearly marked (FICTIONAL)" and that "nothing is stamped on the
  page". The first was true -- `FICTIONAL` is rendered inside the invented
  authority name and is in the ground truth -- and the second was wrong as
  written: what was actually removed was a *separate* notice field. The two
  statements were about different things and conflating them was an error.
  There is now an explicit `SPECIMEN_MARK` line on both identity layouts.
- **The specimen mark is a normal rendered line, so it is in the ground truth.**
  A mark burned into the image but absent from the reference text would be read
  by OCR and scored as inserted characters, inflating CER for reasons that have
  nothing to do with the pipeline. v1 layouts do not carry it, and a test
  asserts they do not, so v1 ground truth is untouched.
- **Labels now carry two sets of rule ids.** `expected_rule_ids` is every rule
  that fires; `expected_deciding_rule_ids` is the subset whose outcome matched
  the resolved decision. `BundleVerdict` mirrors this with `all_rule_ids` and
  `rule_ids`. They differ only when severities mix, which is exactly the case
  the multi-rule scenarios create.
- **A real bug fell out of the multi-rule work.** `above_limit_and_duplicate`
  failed on 4 of 18 bundles: the generator set the sum insured from the largest
  amount on *any* document, while the rule compares against the *invoice*
  total. A claim form stating more than the invoice let the generator build a
  bundle it believed breached the limit that the rule correctly disagreed with.
  Fixed by extracting `decisive_claim_amount` so the generator and the rule
  share one definition. The single-rule `amount_above_limit` scenario had the
  same latent bug and had been passing by luck of the draw.
- **Absence is not corruption.** `check-data` fails on changed files and
  generator drift, and only warns on files that are recorded but absent.
  Otherwise `make all` would fail on a fresh clone for anyone who wants the v1
  pipeline and never generates bundles, which would breach the first rule in
  CLAUDE.md. `--strict` fails on absence too.
- **`data/hashes.csv` is tracked**, like `data/corpus/`. It is the only record
  of what the generated corpus is supposed to be; without it the drift found in
  Session 1 is invisible again.
- **Realised split is 48/21/31, not the configured 50/20/30**, and ACCEPT is
  31.7%. With 16 scenarios stratified across ~19 bundles each, the configured
  fractions are not exactly reachable; they remain a target. The ACCEPT band is
  enforced by a test rather than assumed.
- **Not done, deliberately:** the rule engine still runs on ground-truth
  fields. Evaluating it on *extracted* fields is Session 8 work and is now
  noted there, because conflating rule accuracy with perception accuracy would
  make both unreadable.

### Session 1 — 2026-12-02

**Delivered.** Three new layouts (`repair_estimate`, `pan_card`,
`driving_licence`), a YAML rule engine with seven rules, twelve bundle
scenarios, a 52-clause corpus, two CLI subcommands, 66 new tests (200 total).

- **v1 is intact and was verified, not assumed.** The current generator is
  byte-identical to `v1-dip` for all 60 v1 documents, and recomputed CER on the
  committed results matches to 1e-9 on the `pipeline_full` path, which depends
  on exact image bytes. `data.doc_types` is untouched, so `make all` still
  builds the same corpus. *Note:* the on-disk `data/clean` had drifted from the
  committed results at some earlier point; `doculens generate` restored it. The
  drift pre-dated this session — the tagged-generator comparison proves the new
  code did not cause it.
- **Identity layouts are deliberately not reproductions.** The PAN-style and
  licence-style records use this project's ordinary label/value form, invented
  authorities ("BHARAT TAXPAYER IDENTITY AUTHORITY (FICTIONAL)"), and random
  numbers. The brief asked for the synthetic marker in metadata and not on the
  page, so `DocumentRecord.synthetic` carries it and nothing is stamped on the
  image; safety comes from the layouts not being visual replicas.
- **The policy period is not read off the document.** `PolicyRecord` models the
  insurer's policy-master lookup. This was forced: adding policy dates to the
  v1 claim form would have changed its ground-truth text and broken v1
  reproduction. It is also the more realistic design.
- **Rule outcomes resolve ESCALATE > REJECT > ACCEPT**, declared in
  `configs/rules.yaml`. A bundle whose identity is ambiguous or whose paperwork
  is unreadable has not been shown to be *rejectable* either, so a human
  decides. Non-deciding hits are still recorded on the verdict for audit.
- **Checks are named functions in a registry, never expressions from config.**
  Document text is untrusted input; a config able to evaluate expressions over
  it would turn page content into executed code.
- **Labels come from construction, never from the engine.** Each scenario is
  built around a known defect, so the engine can be checked against the labels.
  It agrees on 60/60 bundles. Four of the twelve scenarios are deliberate
  *near misses* (amount exactly at the limit, loss on the last day of cover,
  invoice dated the first day of cover, name reordered with an honorific) that
  must not fire — those are what catch an over-eager rule.
- **Amount-above-limit lowers the sum insured rather than inflating the
  invoice**, so the invoice's internal arithmetic (subtotal, CGST, SGST, total)
  stays consistent.
- **Splits are stratified per scenario.** An unstratified shuffle of ~60
  bundles across 12 scenarios can leave a scenario out of the test split, which
  is a rule nobody is measuring. Allocation is by midpoint position, not by
  rounding counts: `round(0.2 * 2) == 0` silently deletes the validation split.
  *Consequence to accept:* with 5 bundles per scenario the realised split is
  40/20/40 rather than the configured 50/20/30, because 50/20/30 of five is not
  reachable. The configured fractions are a target, not a guarantee, at this
  corpus size.
- **`data/corpus/` is tracked in git**, unlike the rest of `data/`. Clauses are
  authored content: a decision cites a clause id, so the text behind that id
  must not change underneath it. Generated bundles stay ignored.
- **Pydantic added to core dependencies** (pinned `2.14.4`), not to an extra.
  It is light and every tool contract from Session 6 onward needs it; without
  it `make setup && make test` would fail.
- **A v1 test assumption was relaxed, not the layouts padded.**
  `test_generated_document_has_text_and_fields` asserted every layout has more
  than ten fields, which is false for a compact identity record (nine). The
  floor is now declared per layout rather than padding the card with filler.
- **Not done, deliberately:** no Makefile targets for the new subcommands, and
  the rule engine is not wired into `make all`. Both are Session 9 packaging
  work, and `make all` must keep meaning "reproduce v1".
- **Known gap for Session 3:** `unreadable_document` currently fires on
  `DocumentRecord.readable`, set by construction. The `min_confidence: 55.0`
  branch is written and unit-tested but inert until `read_detailed` supplies
  measured confidence.

### Session 0 addendum — 2026-12-02

- **The `OCREngine` widening moves to Session 3, not Session 4.** The
  classifier session is already inside the OCR layer, so the interface change
  lands there and Session 4 consumes it rather than making it.
- **Agreed shape of the widening.** Add `read_detailed(img) -> OCRResult`,
  where `OCRResult` carries the text, the mean confidence, and the words with
  their boxes and per-word confidence. Keep `read(img) -> str` as a thin
  wrapper over `read_detailed`, so every v1 caller and test keeps working
  unchanged and there is one implementation rather than two code paths. This is
  the change `docs/EXTENDING.md` §7 calls out as "a real interface change rather
  than a drop-in"; update that section when it is made.
- **The demo stays Flask.** Session 9 extends the existing `demo/app.py` in
  place. No Streamlit, and no second UI stack.

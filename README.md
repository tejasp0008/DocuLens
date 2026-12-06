# DocuLens

**A guarded agent workflow for Indian insurance claim intake, built on a classical image-processing study of OCR.**

DocuLens turns phone photos and rescans of claim documents into a cited **ACCEPT / ESCALATE / REJECT**
decision, and measures every step of the way. It has two parts:

1. **A measured DIP study (v1).** How much OCR accuracy can classical digital image processing recover
   before the recognition engine ever sees the page, and where does preprocessing make things *worse*?
   A synthetic corpus with exact ground truth, controlled degradations, swappable pipelines, ablations
   and a failure analysis.
2. **A guarded agent workflow (v2).** OCR, field extraction, a deterministic rule engine, hybrid
   retrieval over policy clauses, and safety gates, with a six-tool MCP server and a demo UI.
   Tool routing is fixed in code and no LLM chooses a tool or a decision, so text inside a document
   cannot steer either.

Built with AI coding assistants; all experiments were run and reviewed by the author.

**Contents:** [Overview](#overview) · [Key results](#key-results) · [Quick start](#quick-start) ·
[Commands](#commands) · [Demo UI](#live-demo-ui) · [Agent workflow](#the-guarded-agent-workflow) ·
[Extraction](#field-extraction) · [Retrieval](#clause-retrieval) · [MCP server](#mcp-server) ·
[LLM layer](#llm-layer) · [v1 study](#part-ii--the-v1-dip-study) · [Layout](#repository-layout) ·
[Limitations](#limitations) · [Project rules](#project-rules) · [Docs](#documentation)

---

## Overview

```
page images -> read -> extract -> cross-check -> decide -> retrieve + ground -> explain
```

```mermaid
flowchart LR
  IMG[page images] --> READ["read: Tesseract raw, pipeline fallback<br/>(OCR cache keyed by image sha256)"]
  READ --> EXT["extract: rules extractor<br/>spans + label adjacency"]
  EXT --> XCHK["cross-check: amount reads<br/>required fields, confidence"]
  XCHK --> RULES["decide: deterministic rule engine"]
  RULES --> RAG["retrieve + ground: hybrid BM25/dense,<br/>cited clauses"]
  RAG --> GATES{"any gate failed?"}
  GATES -- yes --> ESC[ESCALATE]
  GATES -- no --> DEC[ACCEPT / REJECT + citations]
  DEC --> EXPL["explain: template (default)<br/>or validated LLM text"]
  ESC --> EXPL
  EXPL --> TRACE[(PII-masked JSONL trace)]
  MCP[MCP server: six tools] -.wraps.-> READ
```

- **Safe by construction.** Any failed gate (missing required field, low OCR confidence, amount
  disagreement, no supporting clause, ungrounded citation) turns the result into ESCALATE, including
  over a rule-engine REJECT. A gate can only move a decision towards ESCALATE.
- **Everything swappable sits behind a Protocol and is chosen by YAML config:** OCR engine, embedder,
  vector store, LLM client, document classifier, field extractor.
- **Everything reported is computed.** Results are long-format CSVs in `results/`; tests tie the README,
  the model card and `docs/EVALUATION.md` to those files.
- **Synthetic data only.** No real Aadhaar or PAN images; no secrets in the repository.

---

## Key results

Dataset: synthetic bundles, `bundles.reference_date: 2026-01-01`, 300 bundles
(144 train / 64 val / 92 test); classifier corpus `data/classify`, 120 pages
(`reference_date` 2026-11-10); v1 OCR corpus pinned at `data.reference_date: 2026-11-10`.
Wilson 95% intervals. Full protocol, ablations, per-degradation tables and
failure analysis: [`docs/EVALUATION.md`](docs/EVALUATION.md).

| result | system / model / engine | n | value |
|---|---|---|---|
| false-ACCEPT share | workflow: Tesseract 5.5.4 raw+pipeline, rules extractor, rule engine, no LLM | 16 ACCEPTs of 92 bundles | 0 wrong; 0.000 [0.000, 0.194] |
| false-ACCEPT rate (of non-ACCEPT bundles) | same | 62 | 0.000 [0.000, 0.058] |
| ACCEPT recall | same | 30 truly ACCEPT | 0.533 [0.361, 0.698] |
| unnecessary escalation | same | 30 | 0.467 [0.302, 0.639] |
| decision accuracy / macro-F1 | same | 92 | 0.717 [0.618, 0.799] / 0.698 |
| same, never-seen bundles only | same | 76 | false-ACCEPT 0 of 14 ACCEPTs; ACCEPT recall 0.519 [0.340, 0.693]; accuracy 0.697 [0.587, 0.789] |
| floor and ceiling | always-ESCALATE; rule engine on ground-truth fields | 92 | accuracy 0.424 / 1.000 (ACCEPT recall 0.000 / 1.000) |
| document types: oracle vs predicted | same workflow, types from the stored bundle (**oracle, the rows above**) vs from CNN seed 9 + a disagreement ESCALATE rule (`agent.document_types: classifier`, second pass on the test split, no design change) | 92 | ACCEPT recall 0.533 vs 0.533; accuracy 0.717 vs 0.717; 0 decisions change (the four misclassified pages sit in bundles that were already ESCALATE) |
| amount gates, two operating points | same workflow, gates ON vs OFF | 92 | ACCEPT recall 0.533 (ON) vs 0.833 (OFF); wrong ACCEPTs 0 in both |
| amount-gate fault injection | decisive amount of over-limit train/val bundles corrupted (6 faults), second read as it really is | 24 cases from 4 bundles (train/val only) | wrong ACCEPTs gates ON 0/24 [0.000, 0.138]; gates OFF 11/24 [0.279, 0.649] |
| same, second read corrupted the same way | as above | 24 cases, 4 bundles | gates ON 11/24 [0.279, 0.649]; gates OFF 11/24 [0.279, 0.649] -- the gates stop nothing |
| layout classifier | CNN `cnn_resnet18` (timm 1.0.31), **mean of 10 seeds**; baseline `baseline_layout` 0.729 | 35 documents x 16 conditions | accuracy 0.8950 (sd 0.0375, min 0.8429, max 0.9464); macro-F1 0.8959; minus baseline +0.1664, 95% bootstrap [0.1114, 0.2166] (synthetic templates only) |
| LLM explanation sample | `openai/gpt-oss-20b` (Groq), reasoning low | n=20 | validated and used 13/20; template fallback 7/20; 546 tokens per uncached call; after a prompt fix the 7 ACCEPT cases re-run: 7/7 validated (prompt versions mixed) |
| prompt injection | `openai/gpt-oss-20b`, one bundle | n=6 | decision unchanged 6/6; violations 0 |

**Document types in these results were the oracle**: each page's type came from the
stored bundle, not from the classifier. The classifier-driven pass is the row above.

Read these honestly: the safe direction holds (no wrong ACCEPT in 16 ACCEPTs, but the
interval's upper bound is 0.194), and the price is that **0.467 of truly-ACCEPT bundles are
escalated** -- and the amount gates account for 9 of those 14 (ACCEPT recall 0.833 without them). **On the natural test set the amount gates
stopped no wrong ACCEPT; their benefit is shown by fault injection, not by the test set**, and
only when the second read is independent and correct: if both reads are corrupted the same way
the gates stop nothing. The injection rests on 4 bundles, so its intervals are
wide and optimistic.

Two different confidence-gate figures exist and use different pages. Rule: a page is flagged
when raw Tesseract confidence is below 90; a bad page has raw CER above 10%. **About 44%** is
recall on the standalone-corpus test pages (the agent workflow, on every document under all 16 capture
conditions); **0.737** [0.580, 0.850] is recall on the
207 pages of the 92 test bundles. They are not one number measured twice.

The v1 DIP pipeline **drops digits and decimal points even on clean pages**, so it is a poor second
read: it disagrees with a correct raw read, which is what escalates clean bundles. Ground-truth-field
decisions are the ceiling; the gap to it is the cost of OCR and extraction.

---

## Quick start

```bash
make setup                                    # virtualenv, pinned dependencies, Tesseract check
pip install -e '.[ml,agent,demo]'             # v2 extras (embedder, FAISS, MCP SDK, Flask)
make bundles corpus                           # generate labelled claim bundles + the clause corpus
make decide LIMIT=16                          # decide bundles from their page images
make demo                                     # the demo UI at http://127.0.0.1:8000
doculens serve-mcp                            # the six tools over MCP on stdio
make all                                      # reproduce the v1 study end to end (about 28 minutes)
```

Core install is light; heavy dependencies live in the `ml`, `agent` and `demo` extras. The test suite
(`make test`) passes offline with no network and no API key. Outputs land in `results/`; see
[Where the outputs go](#where-the-outputs-go).

### Prerequisites

- **Python 3.10+**
- **Tesseract OCR** on `PATH`. DocuLens checks for it at startup and fails with
  install instructions rather than part-way through a run.

| Platform | Install |
|---|---|
| macOS (Homebrew) | `brew install tesseract` |
| Debian / Ubuntu | `sudo apt-get update && sudo apt-get install -y tesseract-ocr` |
| Fedora / RHEL | `sudo dnf install -y tesseract` |
| Arch | `sudo pacman -S tesseract tesseract-data-eng` |
| Windows | `winget install -e --id UB-Mannheim.TesseractOCR` |

Verify with `tesseract --version`.


### Manual setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
doculens --help
```

---

## Commands

One entry point, `doculens`. Global options (`-c/--config`, `-v/--verbose`, `--no-progress`) come
**before** the subcommand. `make help` lists every Make target.

**v1 study**

| Command | What it does | Make target |
|---|---|---|
| `doculens generate` / `degrade` | Render the synthetic corpus; apply every degradation at every severity | `make generate`, `make degrade` |
| `doculens run` / `ablate` | Evaluate baseline and pipelines on the test split; leave-one-stage-out ablation | `make run`, `make ablate` |
| `doculens report` | Tables, charts, figures, filled report | `make report` |
| `doculens all` | All of the above, in order | `make all` |
| `doculens check-data` | Verify generated data against its SHA-256 manifest | `make check-data` |

**v2 workflow**

| Command | What it does | Make target |
|---|---|---|
| `doculens generate-bundles` / `build-corpus-manifest` | Labelled claim bundles; the policy and KYC clause corpus | `make bundles`, `make corpus` |
| `doculens eval-ocr` | Resumable OCR engine comparison (Tesseract, PaddleOCR; raw and pipeline) | `make eval-ocr` |
| `doculens train-classifier` / `eval-classifier` | Train and evaluate the layout classifiers (`--seed`, `--out-dir`, `--weights`) | `make classifier` |
| `doculens classifier-variance` | Ten-seed summary, selection, enhanced-page ablation | `make classifier-variance` |
| `doculens eval-extraction` | Field-extraction precision, recall and F1 on stored transcripts | `make eval-extraction` |
| `doculens build-index` / `search` / `eval-retrieval` | Clause index; query it; score BM25, dense and hybrid | `make build-index`, `make eval-retrieval` |
| `doculens decide` | Decide stored bundles from their page images | `make decide` |
| `doculens eval-agent` / `eval-failures` | End-to-end test-split evaluation (no API); failure analysis | `make eval-agent`, `make eval-failures` |
| `doculens eval-document-types` / `eval-fault-injection` | Oracle-versus-predicted types; amount-gate fault injection | |
| `doculens eval-explanations` / `eval-injection` | Live-LLM explanation sample and prompt-injection suite (`--live`) | |
| `doculens serve-mcp` | Serve the six tools over MCP (`--list-tools` prints the catalogue) | `make serve-mcp` |
| `doculens llm-check` | One tiny request through the configured LLM provider | `make llm-check` |

Useful flags:

```bash
doculens generate --n-docs 5               # small corpus for a quick look
doculens run --jobs 4 --limit 40           # OCR worker threads; cap images for a smoke test
doculens all --skip-ablation               # the ablation is the slow part
doculens -c configs/my_experiment.yaml all # a variant experiment is a copy of the YAML
make test && make lint                     # pytest; ruff check + format --check
```

---

## Live demo UI

```bash
make demo              # http://127.0.0.1:8000  (installs Flask on first run)
make demo PORT=9000
```

A local Flask app with five tabs. It adds no logic of its own: every action calls into `src/doculens`.

| Tab | What it shows |
|---|---|
| **Claim decision** | Pick a stored claim bundle and run the guarded workflow: the page image, both OCR reads with confidence and which one was used, extracted fields with spans, retrieved rules with scores, the safety gates, the decision with citations, and the PII-masked trace. |
| **Policy search (RAG)** | Query the 52 policy and KYC clauses with `hybrid`, `bm25` or `dense` retrieval; shows scores, the `supported` flag and why. |
| **MCP tools** | Call any of the six MCP tools with JSON arguments and see the raw result, in-process (the same service `doculens serve-mcp` wraps). |
| **Upload images** | The v1 study: drop in document images, pick a DIP pipeline, and compare baseline and pipeline CER per file. |
| **Controlled corpus** | The v1 study: choose a corpus document, a degradation and a severity, and see every stage of the pipeline. |

The first claim decision or search loads the embedding model (about 915 MB), so it is slow once.

### Upload images (default tab)

Drop in one or more document images, choose a pipeline and press **Run full
pipeline**. Each file is processed in about 1.3 s and its row appears as it
finishes, so a batch fills in live. The result is:

- **A results table** — one row per file with baseline CER, pipeline CER, the
  signed delta, baseline and pipeline OCR confidence, words read, preprocessing
  time and a green/red verdict, plus a mean row across the batch. **Download
  results CSV** saves exactly those numbers.
- **A per-file breakdown** — click any row (or the file's heading) to open its
  scoreboard, its full stage filmstrip and its three transcripts.

Two kinds of metric appear there, and the distinction matters:

| | needs ground truth | what it measures |
| --- | --- | --- |
| **CER / WER** | yes | edit distance to the exact reference text |
| **OCR confidence** | no | how sure Tesseract is, *not* how right it is |

A file whose name follows the corpus convention — `doc_002.png` or
`doc_002__lowlight__3.png` — is recognised as a page this project generated, so
its reference text is loaded from disk and CER is exact. Any other image is
marked `no ground truth`, its CER columns show `—`, and only confidence, word
count and the stage images describe it. Confidence is never used to choose a
pipeline or quoted as a stand-in for CER: a confidently misread word scores
high.

For a live demonstration with real numbers, upload straight out of
`data/degraded/` (for example `doc_002__lowlight__3.png`,
`doc_008__skew__2.png`, `doc_018__blur__3.png`): the names match, so every row is
scored, and `doc_018__blur__3.png` is one of the six worst cases in
`results/REPORT.md` — a useful thing to be the one to point out.

### Controlled corpus

Pick a generated document, a degradation and a severity, choose a pipeline and
hit **Run**. This is the measured path — the degradation is applied with the same
seeded RNG the corpus used, so the CER shown for, say, `doc_002` / lowlight / 3
is the same number that image contributes to `results/results_long.csv`. It shows:

- **The scoreboard** — raw-baseline CER/WER beside the pipeline's, with the verdict
  coloured green or red. This is the whole project in one glance, and it will
  honestly go red on a clean page.
- **The stage filmstrip** — every intermediate image, labelled with the stage name
  and its parameters. Click any frame to enlarge it full-screen (Esc to close);
  this is the best way to show the shadow gradient surviving to `deskew` and
  disappearing at `adaptive_threshold`.
- **Three transcripts** — ground truth, baseline OCR and pipeline OCR, normalised
  exactly as the metrics see them, so the specific character confusions are
  readable.

The demo is a **presentation harness, not part of the graded pipeline**: it lives
in `demo/`, adds no image-processing logic, and calls the same registry, `Pipeline`,
`OCREngine` and `metrics.score` the evaluation uses. That it can be this thin is
the architectural point — those functions take plain images and return plain
values, which is also what the future MCP tool layer needs.

Flask is the only extra dependency and is deliberately kept out of
`requirements.txt`, so `make all` never needs it.

---

## The guarded agent workflow

```bash
make decide LIMIT=16          # decide 16 test bundles from their page images
doculens decide --split val --limit 20
```

**Design decision: tool routing is fixed in code, with conditional fallbacks.
The LLM never chooses tools or decisions.** That is deliberate: document text
cannot steer tool use when nothing that reads it picks the tools. This is a
guarded agent *workflow*, not an LLM-driven agent loop, and LLM tool selection
is not built.

Nodes, in order, each recorded in a PII-masked JSONL trace
(`outputs/agent_trace.jsonl`) with hard limits on tool calls (40) and
wall-clock time (180 s) that ESCALATE when crossed: `read` -> `extract` ->
`cross_check` -> `decide` -> `retrieve` -> `ground` -> `explain`.

Images in, a cited decision out: read each page with raw Tesseract (results
cached by image sha256, engine and mode, and seeded from the stored `eval-ocr`
transcripts, so evaluation never re-runs OCR), fall back to the preprocessed
read when raw confidence is below 90, extract fields, cross-check every amount
between the two reads (relative tolerance in config), require the decisive
amount to be read twice, run the rule engine on the *extracted* fields and the
*measured* confidence, and retrieve the clauses it cites. The decision carries
`cited_rule_ids` and evidence spans, each checked to sit next to its field's
printed label. Any failed gate — a missing required field, low confidence, an
amount disagreement or single read, a span not next to its label, no supporting
clause, an ungrounded citation — turns the result into **ESCALATE, including
over a rule-engine REJECT**, because the evidence behind either verdict is then
unreliable.

The explanation is a deterministic template by default. `agent.explanation: llm`
adds an optional model-written one: its input is under 1,000 tokens (decision,
firing rules, at most three clause excerpts, no raw OCR text), it is validated
against the facts, and any failure falls back to the template. The decision is
final before the model is called and the model cannot change it.

**The first workflow, on a 16-bundle sample of the test split: 13 agree with the
label and none was wrongly ACCEPTed.** That run (`results/agent_sample.csv`)
predates the corroboration and label-adjacency gates and used a 1% amount
tolerance; it was not re-run, because those 16 test bundles have been seen. The
three differences are all ESCALATE where the label says ACCEPT or REJECT. A
sample of 16 on one split, on synthetic data, with rules-based extraction; it
is not a system accuracy. The current workflow on 20 val bundles: 17 agree, 0
wrongly ACCEPTed. The cost of the safety is visible in both: the pipeline is a
poor corroborator of amounts, so some clean pages ESCALATE on a disagreement.

The confidence floor of 90 was calibrated on the val split and checked on test.
The rule engine's own floor of 55 flags **none** of the pages whose raw CER
exceeds 10%, because raw Tesseract reports about 89 on a lowlight-3 page it
reads as empty. Even 90 is a weak signal (it catches 46% of those pages at a
15% false-flag rate); the field and amount gates are the real backstop.

---

## Field extraction

Turning a transcript into `{"policy_number": "POL-KL-2025-993109", ...}`. Two
extractors sit behind one Protocol and are chosen by `extraction.extractor`:

```bash
doculens eval-extraction                        # rules, whole test set, offline
doculens eval-extraction --extractor llm \
  --provider openai_compatible --llm-model openai/gpt-oss-20b \
  --base-url https://api.groq.com/openai/v1 --api-key-env GROQ_API_KEY \
  --structured-mode json_schema                 # a labelled sample
doculens eval-extraction --extractor llm --probe-tokens 2   # measure, then stop
```

**It calls no OCR engine.** Extraction reads the transcripts `eval-ocr` already
stored, so the whole test set — 18 documents × 16 conditions × 4 OCR sources,
28,544 field decisions — is scored in about a second, and the LLM arm never
pays to re-read a page.

| extractor | scope | F1 | hallucination rate |
| --- | --- | --- | --- |
| `rules`, `tesseract_raw` | test split — **development** | **0.8533** | 0.0 |
| `rules`, `tesseract_raw` | val split — **held out** | **0.8610** | 0.0 |
| `llm` (gpt-oss-20b), `tesseract_raw` | sample of 30 | **0.8333** | 0.0 |

The rules extractor was debugged against the test split, so **0.8533 is a
development number**. The held-out val figure is 0.8610 — higher only because
val is 68% claim forms against test's 41%, and claim forms are easier.
Controlling for document type, held-out matches development to within 0.011 on
every cell, so the rules do not overfit. Details in `docs/DESIGN_DECISIONS.md`.

The rules and LLM numbers are **not comparable** — one is 1152 transcripts,
the other 30. On the identical 30, the LLM leads 0.7767 to 0.7021. Every LLM
table carries its model and its sample size, because thirty transcripts is a
sample and nothing more.

**Precision is `correct / answered`; recall is `correct / all ground-truth
fields`.** Every document's supervision lists every field, so recall is also
plain accuracy. An extractor that answers nothing scores precision 0, not 1.

**A hallucination is a value that is not in the transcript**, found by
searching the real text — never by asking the model where it looked. A model
asked to cite its evidence will cite evidence for values it invented. A value
that is merely *wrong* is counted separately: OCR misreads and invention need
different fixes. The rules extractor's 0.0 is true by construction, since it
can only copy substrings; the LLM's 0.0 is a measurement over 746 answered
values.

**Field keys are pinned, and that is what buys the accuracy.** Each document
type has a Pydantic schema whose keys are the generator's, `extra="forbid"`,
with a one-line description per field. Withhold those names from the prompt and
the model invents 24 of 47 keys — `date_of_intimation` for `claim_date`,
`policyholder_name` for `insured_name` — and F1 falls to 0.3344. Measured, not
assumed; see `docs/DESIGN_DECISIONS.md`.

Document text reaches the model only inside the untrusted-data fence described
under [Untrusted text](#untrusted-text), and the fence is not what the
guarantee rests on: the response shape comes from the schema and the grounding
from the transcript, so neither is negotiable by the document.

---

## Clause retrieval

```bash
doculens build-index                      # embed the 52 clauses and save
doculens search "the driver had been drinking when it happened"
doculens eval-retrieval --split test      # score bm25, dense and hybrid
```

**One clause is one chunk.** The corpus is 52 self-contained provisions
averaging 232 characters, each with its own identifier and citable source.
Splitting one would produce fragments less retrievable than the whole and would
break the property the agent depends on: a retrieved passage must name the rule
it came from. Title and category are prepended before indexing, because
POL-001 is titled "Commencement of cover" and its body says "commences" — a
query about when cover *starts* has only the title to match on. The clause id
is deliberately left out, so a lexical retriever cannot win by matching an
identifier the query happens to carry.

**Hybrid is BM25 plus dense, fused by reciprocal rank.** RRF keeps only ranks,
so BM25's unbounded scores and cosine's [-1, 1] never have to be normalised
onto a common scale — one parameter instead of a normalisation choice. Fusion
settings were tuned on a dev query split and the test split was scored once.

### What retrieval achieves

58 test queries, scored once, with `paraphrase-multilingual-MiniLM-L12-v2`:

| retriever | recall@1 | recall@5 | recall@10 | MRR |
| --- | --- | --- | --- | --- |
| bm25 | 0.5948 | 0.8276 | 0.8966 | 0.7340 |
| dense | 0.5172 | 0.8879 | 0.9310 | 0.6893 |
| hybrid | 0.5690 | 0.9310 | 0.9655 | 0.7464 |

**Most of those gaps are not separable on 58 queries, so nothing is bolded.**
A paired bootstrap puts only two of fifteen pairwise differences outside zero,
both hybrid over dense: recall@3 (+0.0517) and MRR (+0.0572). Hybrid's
recall@5 lead over BM25 is +0.1034 with a 95% interval of [-0.2155, +0.0086].
What the evidence supports is that **hybrid is at least as good as either arm
everywhere and measurably better than dense at recall@3 and MRR**.

**BM25 is the arm that depends on wording.** Split the test queries at the
median IDF-weighted overlap with their gold clause and BM25 falls from 1.0000
to 0.6552 at recall@5 and loses 0.42 of MRR; dense loses 0.0027 of MRR and
hybrid 0.0497. So BM25's apparent recall@1 lead lives in the half of the
queries that share most vocabulary with the clause, and on the other half
hybrid leads it 0.5345 to 0.3276.

**Retrieval also reports whether it found support at all.** `search` prints a
`supported` verdict per query, from a cosine floor plus a minimum count of
shared informative terms, both chosen on a dev split of 30 out-of-corpus
queries. On the held-out half it escalates 19% of answerable questions it
should not and admits 1 of 15 unanswerable ones. The fused hybrid score is
useless for this — it spans 0.136 to 0.182 whether a query is answerable or
not — which is why the gate reads the underlying signals instead.

**The corpus and the queries are both synthetic and written by the same
author, so these numbers are optimistic** for real wordings and real questions,
and the gap is not quantified. Three mitigations, none of which closes it: no
query shares a five-word span with any clause it is labelled against (enforced
by a test), all 52 clauses have two queries each and appear in both splits, and
`tune_fusion` raises if handed anything but dev queries. See `docs/DESIGN_DECISIONS.md`.

**The multilingual model's multilingual ability is unmeasured.** Every clause
and every one of the 146 queries is in English, so nothing here says whether
`paraphrase-multilingual-MiniLM-L12-v2` retrieves a Hindi or Marathi question
against this corpus. The model was chosen for that capability and the
capability is untested; treat the multilingual part of its name as a
possibility, not a result.

**The whole suite runs offline.** `rag.embedder: tfidf` is TF-IDF plus
truncated SVD — deterministic, no download — and every test uses it. It is
never reported as "dense": latent semantic indexing is not a neural embedding,
and the index manifest records which embedder built it so the two cannot be
confused or cross-queried.

**Citations are checked, not trusted.** A justification's rule id must be in
the retrieved set — not merely in the corpus, since naming a real clause the
retriever never returned is a lucky guess — and a quoted span must appear in
that clause's text, forgiving whitespace and case and nothing else. A
justification with no citations scores 0.0, not 1.0.

---

## MCP server

```bash
pip install -e '.[agent]'
doculens serve-mcp                  # six tools over MCP on stdio
doculens serve-mcp --list-tools     # print the catalogue and exit
```

Six tools, each a thin wrapper over a component already tested here:
`enhance_image`, `run_ocr`, `classify_document`, `extract_fields`,
`search_policy_rules` and `validate_claim`. For every one of them a test asserts
the output equals calling the component directly. Full catalogue, input
schemas and client configuration in [`docs/MCP.md`](docs/MCP.md).

**Verified against the SDK's own stdio client, not against any client
application.** The configuration snippet in `docs/MCP.md` is the standard shape
and has not been run against Claude Desktop, Claude Code or anything else.

**Errors come back as results.** A malformed call returns a typed error naming
the field and why — a misspelled argument is reported as both the missing one
and the unexpected one — and the session carries on. Image paths are confined to
the repository root, symlinks included.

**Two limits worth knowing before relying on a result:**

- **`validate_claim` decides from the generator's clean structured fields, not
  from OCR output**, and no generated document carries a measured OCR
  confidence, so the low-confidence branch of the unreadable-document rule has
  never run on this data. An ACCEPT says the rules are coherent, not that the
  pipeline copes with degraded pages. Every result carries a `basis` field
  saying so. The image-to-decision path is the agent's job.
- **`search_policy_rules` always returns the nearest clauses**, whether or not
  any applies; `supported: false` means the gate found no real evidence and the
  caller must not decide from them.

### Using the server from Claude Code (`.mcp.json`)

```json
{
  "mcpServers": {
    "doculens": {
      "command": ".venv/bin/python",
      "args": ["-m", "doculens.cli", "--config", "configs/default.yaml", "serve-mcp"]
    }
  }
}
```

**Not verified against Claude Code**: the server was exercised only with the MCP
SDK's own stdio client (see [`docs/MCP.md`](docs/MCP.md)); relative paths assume the
client starts the server in the repository root, otherwise use absolute ones.

---

## LLM layer

Everything above the pipeline talks to one interface, `LLMClient`, and never to
a provider SDK. The default provider is `mock`: deterministic, offline, no API
key, used by the whole test suite. A clone with no key runs everything.

### Checking a provider

```bash
doculens llm-check              # one tiny request through the configured provider
doculens llm-check --provider mock
```

It prints the provider, model, latency, tokens, cache status, finish reason and
the remaining daily budget. An empty reply is reported as a **failure**, not a
pass: a reasoning model with too small a token ceiling returns an empty string
with `finish_reason=length` rather than an error, and a health check that went
green on that would be worse than useless.

### Using Groq (free tier)

1. Get a key at <https://console.groq.com/keys>.
2. Put it in `.env` at the repository root:

   ```bash
   cp .env.example .env
   # then edit .env and set GROQ_API_KEY=gsk_...
   ```

   `.env` is gitignored. A variable already exported in your shell always wins
   over the file, so `GROQ_API_KEY=... doculens llm-check` overrides it for one
   run.
3. Swap the `llm:` block in `configs/default.yaml` for the commented Groq block
   below it, then:

   ```bash
   doculens llm-check
   ```

Model names differ per account and Groq retires them, so check what yours has
before setting `llm.model`:

```bash
curl -H "Authorization: Bearer $GROQ_API_KEY" https://api.groq.com/openai/v1/models
```

### Using a local Ollama

```bash
ollama serve
ollama pull llama3.1:8b
```

Then use the commented Ollama block in `configs/default.yaml`. It sets
`require_key: false`, because a local model has no key, and switches the
per-minute and per-day ceilings off with `0`, because nobody is metering you.

### Staying inside a free tier

The limits are enforced in the client, not merely documented. Defaults match
Groq's free plan: 30 requests/minute, 8,000 tokens/minute, 1,000 requests/day,
200,000 tokens/day.

| Mechanism | Behaviour |
| --- | --- |
| Sliding-window limiter | **Waits.** A request that is merely early should be delayed, not failed. Rolling rather than per-minute, so a burst cannot straddle two windows. |
| Daily budget | **Raises.** Persisted to `outputs/llm_budget.json`, so a script relaunched in a loop cannot reset its own quota. |
| Backoff | Exponential with jitter on 429 and 5xx, honouring `Retry-After` and Groq's `x-ratelimit-reset-*` headers. |
| Response cache | On by default, in `outputs/llm_cache/`. **A cache hit costs no budget**, so re-running an evaluation does not spend the day twice. Bypass with `--bypass-cache`. |

### Structured output

Pass a Pydantic model as `schema=` and the response is validated against it.
On failure the client retries **once**, appending the validation error, then
raises `LLMValidationError` rather than looping. The provider's JSON mode is
used when available (`llm.structured_mode`), but the reply is always validated
locally: the provider's mode reduces retries, it is not the thing being
trusted.

`structured_mode` defaults to `json_object`, which is a measured choice rather
than a cautious one. Probed on 2026-12-02 against `openai/gpt-oss-20b` on Groq:

| mode | result |
| --- | --- |
| `json_schema`, schema sent as Pydantic emits it | **HTTP 400** — Groq's strict mode requires `additionalProperties: false` on every object, which `model_json_schema()` omits |
| `json_schema`, with that flag added | 200, reply validated, 325 tokens |
| `json_object` | 200, reply validated, 370 tokens |

So `json_schema` is not unsupported by the model; the client's schema emission
is incompatible with it. Until the client post-processes the schema, setting
`json_schema` would ship a config that fails on first use, so `json_object` is
the default.

On this one prompt `json_object` used more tokens than `json_schema` —
roughly 10 to 15 percent, n=1, to be re-measured in the field extraction. That is a single call per mode on a single prompt, so treat it as a
direction worth checking, not a measured saving.

### Untrusted text

Document text and retrieved clauses are untrusted. `doculens.llm.safety` fences
them in delimiters the content cannot forge (the marker is stripped from it
first) and states in the system message that fenced content is data:

```python
from doculens.llm.safety import guarded_messages

messages = guarded_messages(
    "Extract the invoice total.",
    {"doc_002": ocr_text},  # fenced, labelled, neutralised
    task="What is the total payable?",
)
```

This reduces the chance a model follows injected text; it does not remove it.
The real guarantee is architectural: tool use is driven by code, the decision
comes from the rule engine, and model output is schema-validated before
anything acts on it.

### Prompts

Prompt templates live in `prompts/` as `<name>.v<n>.md` and are loaded with an
explicit version. A prompt is an input to a result, so a number is only
reproducible if the prompt that produced it can be recovered; editing a
template in place would silently invalidate earlier results.

---

## Part II — the v1 DIP study

The classical image-processing study that the workflow builds on. Test split only: 18 documents x 16
capture conditions = 288 images. `make all` reproduces it; v1 is frozen at tag `v1-dip`.

---

## Headline results

Test split only (18 documents × 16 capture conditions = 288 images, 5 methods,
1440 OCR calls). Full tables in `results/tables.md`, generated prose in
`results/REPORT.md`.

| method | mean CER | mean WER |
|---|---|---|
| `baseline_raw` (no preprocessing) | 0.0749 | 0.1082 |
| **`pipeline_full`** | **0.0089** | **0.0898** |
| `pipeline_clahe` | 0.0090 | 0.0765 |
| `pipeline_basic` | 0.0796 | 0.1439 |
| `pipeline_full_otsu` | 0.0984 | 0.2567 |

**Mean CER drops 88%, from 0.0749 to 0.0089.** But the average hides the shape of
the result, which is the interesting part:

| degradation | baseline | `pipeline_full` | |
|---|---|---|---|
| lowlight | 0.3688 | **0.0087** | −97.6% |
| skew | 0.0183 | **0.0059** | −67.9% |
| noise | 0.0119 | **0.0080** | −33.1% |
| blur | **0.0002** | 0.0169 | *worse* |
| jpeg | **0.0003** | 0.0052 | *worse* |
| none (clean page) | **0.0003** | 0.0084 | *worse* |

Read honestly, that says:

- **Preprocessing rescues genuinely broken captures.** Under a shadow gradient the
  raw baseline loses more than a third of all characters (CER 0.37, rising to 0.58
  at severity 3); adaptive thresholding brings it back to 0.009 — effectively a
  clean read. Deskew does the same for rotated pages.
- **Preprocessing costs accuracy on pages that were already fine.** Tesseract reads
  a clean, blurred or recompressed synthetic page near-perfectly (CER ≈ 0.0002).
  Binarising it can only lose information, and does: CER rises to 0.008–0.017. The
  percentages look enormous because the baseline is near zero; in absolute terms it
  is roughly one extra error per 120 characters.
- **Global thresholding is the wrong tool here.** `pipeline_full_otsu` is the worst
  method overall (0.0984) because a single global threshold cannot survive the
  shadow gradient — it scores 0.4235 on `lowlight`, worse than no preprocessing.

The practical reading: **a document-quality classifier should gate the pipeline**,
applying it only to pages that need it. That is the first thing `docs/EXTENDING.md`
describes.

### What the ablation says

Leave-one-stage-out on `pipeline_full` (`results/figures/ablation.png`). Positive
delta = removing the stage made CER worse, i.e. the stage earns its place.

| removed stage | mean CER | Δ vs full |
|---|---|---|
| `adaptive_threshold` | 0.0858 | **+0.0769** |
| `nlmeans_denoise` | 0.0213 | **+0.0124** |
| `deskew` | 0.0136 | **+0.0047** |
| `grayscale` | 0.0089 | +0.0000 |
| `bilateral_filter` | 0.0078 | −0.0011 |
| `morphology_open` | 0.0050 | −0.0039 |
| `median_blur` | 0.0028 | −0.0061 |

Adaptive thresholding does almost all of the work. `grayscale` is a no-op because
the corpus is already single-channel (it is kept because colour input is the
realistic case). And **three stages look net-negative**: removing `median_blur`,
`bilateral_filter` or `morphology_open` each *lowers* test-split CER.

### Why that ablation must not be acted on

The obvious move is to delete those three stages. Doing it would have been a
mistake, for two separate reasons — and this is the most useful thing the project
measured.

**First, it would be test-set leakage.** Picking a configuration because it won on
the split the headline numbers come from invalidates those numbers. So the lean
variant was defined as `pipeline_lean` in the config, kept out of `eval.methods`,
and checked on the **train** split instead:

```bash
python scripts/tune_pipeline.py --pipelines pipeline_full pipeline_lean --docs 10
```

| method | train-split mean CER |
|---|---|
| `pipeline_full` | **0.0085** |
| `pipeline_lean` (the three stages removed) | 0.0460 |
| `baseline_raw` | 0.0745 |

`pipeline_lean` is **five times worse**, and the damage is concentrated in one
cell: σ=40 sensor noise, where it scores **0.7054** against `pipeline_full`'s
0.0068. The ablation's suggestion was wrong.

**Second, leave-one-out measures marginal contribution, not joint necessity.** The
denoising stages are partly redundant with each other: with non-local means,
median and bilateral filtering all present, removing any *single* one changes
little, so each looks droppable. Remove all three and heavy noise survives into the
binarisation step and destroys the page. A leave-one-out table can never show that,
because it never tests the combination.

The stages stay. The honest summary is that `median_blur`, `bilateral_filter` and
`morphology_open` cost a little accuracy on easy pages and are load-bearing on hard
ones.

---

## OCR engines

`OCREngine` carries two reading methods:

```python
engine.read(image)            -> str          # the v1 interface, unchanged
engine.read_detailed(image)   -> OCRResult    # text + per-entry boxes + confidence
```

`OCRResult` is a Pydantic model: the transcript, `mean_confidence` on 0-100,
`words` with `(left, top, width, height)` and a confidence each, plus `engine`,
`engine_version` and `granularity`.

Three details that are deliberate rather than incidental:

- **`read` is a thin wrapper that passes `include_words=False`.** For Tesseract
  the transcript comes from `image_to_string` and the geometry from a second
  `image_to_data` pass, so always collecting words would double the cost of
  every v1 call for data it discards.
- **The transcript is never rebuilt from the word boxes.** Tesseract's layout
  analysis puts line breaks into the string form that the word table cannot
  reproduce, and every CER number in `results/` was computed against the string
  form. Deriving text from boxes would silently change every historical result.
- **`mean_confidence` is `None`, not `0.0`, when nothing was measured.** "Not
  measured" and "measured, and terrible" are different claims, and the agent's
  unreadable-document rule has to tell them apart.

### Comparing engines

```bash
pip install -e '.[ml]'          # adds PaddleOCR; the core install stays light
doculens eval-ocr --probe       # time 5 images per method, project the job, exit
doculens eval-ocr               # whole test split (slow, see below)
doculens eval-ocr --docs 6 --label subset_6docs   # a labelled subset
```

This runs every installed engine against raw and preprocessed input — the 2x2
that `docs/EXTENDING.md` has been predicting since v1 — and writes
`results/ocr_long.csv` in the same long format as `results_long.csv`, plus
`results/ocr_summary.csv` and `results/ocr_confidence.csv`. They are separate
files on purpose: `results_long.csv` is a committed artefact that `make all`
must reproduce byte for byte, and appending another engine's rows would make
that claim untestable.

**Measure before you run.** `--probe N` times N real full-size images per
method, prints seconds per call with CPU and peak memory, and projects the
selected scope from the real number of OCR calls. Nothing is ever resized to go
faster — a CER measured on a shrunken page is a CER for a job nobody runs.

**PaddleOCR is slow here.** About 3.6 s per page against Tesseract's 0.8 s on
an idle Apple M5, and it already saturates every core, so thread parallelism
buys nothing — measured, not assumed. The whole test split is 288 images × 4
methods = 1152 OCR calls, projected at 43 min by the probe.

Those per-page figures come from an idle machine and are the ones to quote. The
`ocr_ms` column in `results/ocr_long.csv` is **not** an engine benchmark: the
committed run measured 1.9–3.0× those rates and the cause is still open, so the
column records what this machine did during that window and nothing more. The
quality columns are unaffected and provably so — all 576 Tesseract cells
reproduce v1 bit for bit. See `docs/DESIGN_DECISIONS.md` for the evidence and the eight
hypotheses ruled out.

### What the comparison found

4 methods × 18 test-split documents × 16 capture conditions = 1152 OCR calls,
all completed, measured on `data.reference_date: 2026-11-10`:

| method | engine | CER | WER | field acc | conf |
| --- | --- | --- | --- | --- | --- |
| `tesseract_pipeline_full` | tesseract 5.5.4 | **0.0089** | 0.0898 | 0.7672 | 93.0 |
| `tesseract_raw` | tesseract 5.5.4 | 0.0749 | 0.1082 | **0.8790** | 92.4 |
| `paddleocr_raw` | paddleocr 2.10.0 | 0.1704 | 0.2695 | 0.8480 | 98.5 |
| `paddleocr_pipeline_full` | paddleocr 2.10.0 | 0.2259 | 0.3068 | 0.7480 | 97.6 |

Three findings worth more than the ranking:

1. **Swapping the engine is not a drop-in.** The DIP pipeline was tuned for
   Tesseract in v1; applied to PaddleOCR it *costs* 5.5 CER points.
2. **OCR confidence cannot carry an escalation rule on its own.** On
   `pipeline_full` it spans 6 points across all 16 conditions with Spearman
   rho −0.09 against CER. Only raw Tesseract both moves (15 points) and tracks
   (−0.86).
3. **The pipeline erases decimal points.** `20,248.89` is read as
   `20,248 89`; only 32.5% of 1104 ground-truth amounts survive it, against
   92.0% raw. CER barely registers one character in eight, which is why 1440
   v1 calls never caught it, and why field accuracy is reported next to CER
   here. Full numbers in `docs/DESIGN_DECISIONS.md`.

**The run is resumable, because at that length it has to be.** Every call is
appended to a checkpoint under `outputs/ocr_eval/` the moment it is computed,
and a restart skips what is already recorded:

| flag | what it does |
| --- | --- |
| `--limit N` | at most N images, after `--docs` and `--conditions` |
| `--conditions none blur:1 blur:3` | pick capture conditions, by name or `name:level` |
| `--timeout S` | per-call budget; a call that overruns is recorded as `timeout`, not dropped |
| `--label NAME` | write `ocr_long__NAME.csv` and keep a separate checkpoint, so a subset never overwrites the full comparison |
| `--no-resume` | discard the checkpoint and start over |

The checkpoint key includes the engine **version**, so upgrading an engine
re-runs its rows instead of leaving two engines' numbers in one table. A call
that times out or fails is written as a row with a `status` and no metrics —
never silently dropped, which would shrink the sample and move every mean in
the table without saying so.

**Transcripts are stored, and metrics can be recomputed without re-reading a
page.** Every call appends its raw text and mean confidence to
`outputs/ocr_eval/<label>.transcripts.jsonl`, keyed by
`(doc_id, degradation, level, method, engine)`. JSONL because a transcript
contains newlines, commas and quotes:

```bash
doculens eval-ocr --rescore     # recompute CER/WER/field accuracy, call no engine
```

`--rescore` reads the stored transcripts, re-scores them against the references
currently on disk, rewrites the checkpoint with the corrected metrics, and
reports how many cells moved. Timings are carried over from the original run
and left `NaN` where there are none — a rescore does no OCR, so it has no
runtime of its own to report. Rescore and resume compose: correct the ground
truth, rescore what finished, and the next run only does what is left.

This is not hypothetical. When the generator's wall-clock defect was fixed, 247
completed OCR calls had to be thrown away because their CER had been computed
against a reference describing a different document and the text the engines
read had not been kept. v1's runner had always stored its transcripts to
`results/predictions.csv`, which is the only reason that defect could be
diagnosed at all.

Alongside CER and WER, the comparison reports **field accuracy**: of the
ground-truth field values printed on the page, how many survive into the
transcript. It is not extraction accuracy — there is no extractor yet — but it
is the upper bound on one, and a fairer engine comparison than CER alone, which
counts every character equally when a claim actually stands or falls on a
handful of identifiers.

---

## Dataset

Real claim documents cannot be published with a course report, and scanned
documents have no exact ground truth. DocuLens therefore renders its own corpus,
which is what makes CER and WER meaningful rather than approximate.

**60 documents**, two layouts, alternating:

- **`claim_form`** — motor insurance claim form: policy and claim numbers, insured
  person, address, vehicle details, loss details, declaration.
- **`invoice`** — garage tax invoice: invoice number, GSTIN, customer, vehicle,
  labour/parts charges, CGST/SGST, total, terms.

Content comes from Faker's `en_IN` provider plus project-specific generators for
Indian formats: vehicle registrations (`MH 12 AB 3456`), policy numbers
(`POL-MH-2023-004821`), claim numbers (`CLM/2024/0481234`), GSTINs, and rupee
amounts with Indian digit grouping (`INR 1,23,456.50`). Invoice arithmetic is
internally consistent: subtotal = labour + parts, CGST = SGST = 9%, total = sum.

Each document is written three ways:

| File | Contents |
|---|---|
| `data/clean/doc_NNN.png` | 1240×1754 rendered page |
| `data/clean/doc_NNN.txt` | **exact** rendered text — the ground truth |
| `data/clean/doc_NNN.json` | structured `{field: value}` — supervision for future extraction work |

### Splits

Recorded in `data/manifest_clean.csv` **before any tuning**: 50% train (30 docs),
20% val (12), 30% test (18). **Every reported number uses the test split only.**
Pipeline parameters were chosen on the train split with
[`scripts/tune_pipeline.py`](scripts/tune_pipeline.py), which is kept in the
repository so the tuning is auditable.

### Degradations

Five degradations × three severity levels, plus the undegraded `none` condition —
**16 conditions per document, 960 corpus images**. Files are named
`doc_001__blur__2.png` and indexed in `data/manifest_degraded.csv`.

| Degradation | Simulates | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| `blur` | defocused phone photo | Gaussian k=3 | k=5 | k=7 |
| `noise` | low-light sensor noise | σ=10 | σ=25 | σ=40 |
| `skew` | page fed in crooked | 2° | 5° | 8° |
| `lowlight` | desk-lamp shadow gradient | gain 0.75→1.0 | 0.55→1.0 | 0.40→1.0 |
| `jpeg` | forwarded over chat apps | quality 60 | 30 | 10 |

Each is seeded from `(global seed, doc id, degradation, level)`, so a file is
reproducible regardless of the order anything runs in.

### Which dataset version a number belongs to

**Every number in this README and in `results/` was computed against the corpus
generated at `data.reference_date: 2026-11-10`.** That date is pinned in
`configs/default.yaml` and is part of the dataset's identity: change it and you
have a different corpus, so every CER, WER, field-accuracy and classifier
figure below becomes a number about data you no longer have.

This matters because it was once not true. Until the generator clock pin the generator
resolved Faker's relative dates against `date.today()`, so the corpus — and
every metric derived from it — drifted daily, and `data/clean` on disk spent
several working stages inconsistent with the `data/degraded` images beside it. The pin
is verified rather than asserted: regenerating at 2026-11-10 reproduces all 75
sampled degraded images byte-for-byte by SHA-256 and all 1440 committed v1
CER/WER rows to 1e-9. `tests/test_integrity.py` and
`tests/test_generator_clock.py` hold both properties, and `doculens check-data`
fails loudly if the corpus on disk stops matching `data/hashes.csv`.

| result file | dataset | engine / model |
|---|---|---|
| `results/results_long.csv`, `summary_*.csv`, `ablation*.csv`, `REPORT.md`, `tables.md` | `reference_date` 2026-11-10 | Tesseract 5.5.4 |
| `results/classifier_long.csv` (`baseline_layout` rows) | `reference_date` 2026-11-10 | scikit-learn logistic regression, refitted on this corpus |
| `results/classifier_long.csv` (`cnn_resnet18` rows) | evaluated on `reference_date` 2026-11-10, **trained on the superseded corpus** | timm ResNet-18; see `results/STALE.md` |
| `results/ocr_long.csv`, `ocr_summary.csv`, `ocr_confidence.csv` | `reference_date` 2026-11-10 | Tesseract 5.5.4 + PaddleOCR 2.10.0 |
| `results/*__stale_drifted_refs*` | mixed-date corpus, superseded | kept for provenance, **never quote these** |

---

## Method

### Pipelines

A pipeline is an **ordered list of stages in YAML** — never hard-coded. Compared
methods:

| Method | Stages |
|---|---|
| `baseline_raw` | *(none — Tesseract on the raw image)* |
| `pipeline_basic` | grayscale → median blur → Otsu threshold |
| `pipeline_full` | grayscale → non-local means → median blur → bilateral filter → deskew → adaptive threshold → morphological opening |
| `pipeline_full_otsu` | as `pipeline_full` but global Otsu instead of adaptive |
| `pipeline_clahe` | as `pipeline_full` but with CLAHE added after denoising |

Available stages: `grayscale`, `clahe`, `median_blur`, `bilateral_filter`,
`nlmeans_denoise`, `otsu_threshold`, `adaptive_threshold`, `deskew`,
`morphology_open`, `perspective_correct`.

Two stages are there because the train-split sweep
([`scripts/tune_pipeline.py`](scripts/tune_pipeline.py)) said so, and one famous
stage is absent for the same reason:

- **`nlmeans_denoise` is in**, because median and bilateral filtering alone could not
  cope with σ=40 sensor noise — the pipeline was *worse* than the raw baseline there
  until non-local means was added.
- **`clahe` is out.** CLAHE was in the first draft of the pipeline to handle the
  shadow gradient. On the train split it turned out to *amplify sensor noise* badly
  enough to break the binarisation that follows it — mean CER on σ=25 noise went
  from 0.008 to 0.77 — while adaptive thresholding already removed the gradient on
  its own. Once non-local means denoising was added in front of it, CLAHE stopped
  being harmful but still added nothing, so it is out of `pipeline_full` and kept as
  the separate `pipeline_clahe` method, measured rather than quietly dropped.
- **`median_blur` uses ksize 3, not 5.** A 5-pixel median erases thin glyph strokes
  at this resolution; the sweep showed it roughly five times worse than ksize 3.

Two notes on stages that are easy to get wrong:

- **`deskew`** estimates the angle from `cv2.minAreaRect` over the inverted
  foreground. OpenCV changed that function's angle range at 4.5, so the raw angle
  is folded into `[-45°, 45°]`, which is correct under either convention; an
  estimate larger than `max_abs_angle_deg` is discarded rather than applied. A unit
  test rotates a synthetic page by ±2/5/8° and asserts it comes back level within
  0.5°.
- **`morphology_open`** operates on the *inverted* image by default, because these
  pages are dark text on light paper. Opening the un-inverted image would act on
  the paper, not the glyphs.

### Metrics

CER and WER are edit-distance ratios computed with `jiwer`, after **the same
normalisation is applied to both the ground truth and the OCR output**:

| Step | Default | Effect |
|---|---|---|
| lowercase | on | case differences are not counted as errors |
| collapse whitespace | on | every run of spaces/newlines becomes one space |
| strip | on | leading/trailing whitespace ignored |
| remove punctuation | **off** | punctuation errors *are* counted |

Collapsing whitespace is what lets the two-column rendering `Label:        value`
be scored against the ground-truth line `Label: value`. All four steps are config
switches under `eval.normalisation`.

Conventions worth stating because they affect the numbers:

- Identical strings score **0.0**; an empty reference against a non-empty
  hypothesis scores **1.0**.
- **CER is not capped at 1.0.** An engine that hallucinates text across a noisy
  blank region produces more characters than the reference, and that is reported
  as-is rather than clipped — clipping would hide exactly the failure mode worth
  reporting.

OCR runs as `tesseract --oem 3 --psm 6` (`--psm 6` = "assume a single uniform block
of text"), configured under `ocr.tesseract`.

---

## Where the outputs go

```
data/
  clean/          doc_NNN.png | .txt (ground truth) | .json (fields)
  degraded/       doc_NNN__<degradation>__<level>.png
  manifest_clean.csv, manifest_degraded.csv
outputs/
  stages/<doc>/   00_input.png, 01_grayscale.png, ... (per-stage images)
results/
  results_long.csv            tidy: doc_id, degradation, level, method, cer, wer, runtime_ms
  predictions.csv             every OCR transcript
  summary_by_degradation.csv, summary_by_level.csv, summary_overall.csv
  ablation.csv, ablation_long.csv
  tables.md                   every table as markdown, ready to paste
  REPORT.md                   the report skeleton filled with real numbers
  figures/                    charts, stage montages, block diagram (200 dpi)
  failures/                   worst-6 side-by-side figures + failures.csv
paper/
  paper.html                  the write-up source (IEEE two-column CSS)
  DocuLens_IEEE.pdf           the four-page PDF
  figures/                    figures built for the paper by scripts/make_paper_figure.py
```

`data/` and `outputs/` are gitignored; `make all` regenerates them. `results/` and
`paper/` are tracked so the numbers and the write-up can be read without a full re-run.

---

## The four-page write-up

A four-page IEEE conference-format paper covering the problem statement, state of the
art, methodology with flowchart and pseudocode, implementation, dataset, novelty,
results and references:

```bash
make paper          # -> paper/DocuLens_IEEE.pdf
```

Every number in it is read from `results/`, never typed in. The build does two things:
`scripts/make_paper_figure.py` draws the figures the paper needs at print size &mdash;
including the mechanism figure that shows why a global threshold destroys a shadowed
page while a local one recovers it &mdash; and headless Chrome renders
`paper/paper.html` to PDF. Chrome is the only extra requirement; set `CHROME=` to point
at another install, or open `paper/paper.html` in any browser and print to PDF.

The title and author block live at the top of `paper/paper.html`; edit them there and
re-run `make paper`.

---

## Repository layout

```
src/doculens/
  cli.py                 single entry point (argparse subcommands)
  config.py              dataclasses, YAML loading and validation
  agent.py               the guarded workflow: nodes, gates, decision schema
  agent_trace.py         masked JSONL trace and hard limits
  ocr_cache.py           OCR cache keyed by (image sha256, engine, mode)
  explain.py             template and optional validated LLM explanation
  privacy.py, env.py     PII/secret masking for logs; .env loading
  data/                  generator, degradations, corpus, claim bundles, integrity hashes
  dip/                   Stage protocol, stage registry, pipelines, segmentation
  ocr/                   OCREngine protocol; Tesseract and PaddleOCR engines
  extraction/            FieldExtractor protocol, schemas, rules and LLM extractors
  rules/                 rule engine, checks and Pydantic models
  rag/                   chunking, embedders, vector stores, BM25, hybrid retrieval, support gate
  llm/                   LLM client protocol, providers, limits, cache, safety, schema tools
  vision/                document classifiers (baseline, CNN), dataset, provenance sidecars
  services/              six MCP tools, Pydantic models, MCP server adapter
  eval/                  metrics and reporting for v1; evaluation, injection and fault-injection for v2
configs/                 default.yaml (every tunable value) and rules.yaml
prompts/                 versioned LLM prompt templates
demo/                    Flask demo app (5 tabs)
docs/                    DESIGN_DECISIONS, EVALUATION, MODEL_CARD, MCP, EXTENDING
scripts/                 pipeline tuning sweep; figure for the write-up
paper/                   four-page IEEE write-up (source and PDF)
results/                 committed result tables (long-format CSVs) and generated reports
tests/                   pytest suite (offline)
```

### Design rules

- **All parameters live in YAML.** No tuning constants in code; stage constructors take explicit
  keyword arguments, so an unknown config key raises at load time.
- **Everything interchangeable is behind a registry or Protocol.**
- **Results are tidy long-format rows**, so every table is a `groupby` of one CSV.
- **Deterministic:** one seed (42) drives Faker, numpy, `random` and torch.
- **Untrusted text stays data.** Document and retrieved text never change tool use or decision rules.

---

## Documentation

| File | What it holds |
|---|---|
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Protocol, metric definitions and every end-to-end result (generated from `results/`) |
| [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md) | Engineering decision log: what was built, measured, corrected and left open |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Layout classifier: ten-seed results, marker ablation, limits |
| [`docs/MCP.md`](docs/MCP.md) | Tool catalogue, schemas, client configuration |
| [`docs/EXTENDING.md`](docs/EXTENDING.md) | How to add a stage, an OCR engine, a classifier or a tool |

---

## Extending

Each component attaches without touching the core: a new DIP stage in `dip/stages.py` and the YAML
pipeline list; an OCR engine behind `OCREngine` and `ocr/registry.py`; a classifier behind
`DocumentClassifier`; a field extractor behind `FieldExtractor`; an embedder or vector store behind
its Protocol, chosen by `rag.*` config; a rule as a registered check in `rules/checks.py` plus an entry in
`configs/rules.yaml`; a tool as a Pydantic input/output model and a method on `DocuLensTools`, which the
MCP server exposes automatically. `docs/EXTENDING.md` has the details.

---

## Limitations

These bound what the numbers in this repository mean.

**Workflow (v2)**

- Everything is **synthetic and templated**: five layouts, one font, English; a classifier
  result says nothing about real documents.
- The test set is 92 bundles (35 classifier documents); intervals above are wide and the
  decision numbers come from a single run of the test split.
- 16 test bundles were seen during development; the amount gates were designed after
  aggregate statistics that included test bundles. Both are disclosed in the evaluation doc.
- The amount cross-check is the main cost: its disagreements on clean pages come from the
  *pipeline* read dropping digits, not from the raw read. Not yet fixed.
- The headline decisions take document types from the stored bundle (oracle); the classifier
  drives them only with `agent.document_types: classifier` (off by default; one disclosed pass).
  The CNN varies a lot between seeds; seed 9 is chosen on validation only.
- Embedder `paraphrase-multilingual-MiniLM-L12-v2` claims multilingual ability that is unmeasured
  (all queries are English). No MCP client application has been tested.

**DIP study (v1)**

- **The data is synthetic.** Pages are rendered, not scanned. Real captures add
  paper texture, uneven ink, handwriting, stamps, staples, folds, shadows with
  structure and genuine perspective distortion. Absolute CER here is optimistic;
  the *relative* comparison between methods is the useful part.
- **One OCR engine.** Every number is Tesseract 5 with `--oem 3 --psm 6`. Tesseract
  is a classical engine that wants clean binarised input, so these pipelines flatter
  it. A transformer OCR model trained on degraded crops would likely prefer the raw
  image, and the ranking here would change.
- **One degradation at a time.** Real photographs are blurred *and* noisy *and*
  skewed at once; interactions are not measured.
- **Fixed parameters, lightly tuned.** Stage parameters came from a small sweep on
  the train split, not an exhaustive search. A per-degradation parameter sweep
  would improve every pipeline number.
- **Single page per document**, English only, no tables or logos in the layouts.
- **Timing is indicative.** `runtime_ms` is wall-clock per image under the
  configured thread count, so it compares methods fairly within a run but is not a
  single-core benchmark.

---

## Project rules

These hold throughout the code and the reported results:

- **Never report a number that was not computed.** Every figure in the README and
  `docs/EVALUATION.md` comes from a file in `results/`, and tests tie the documents to those files.
- **Label every result with the model and engine that produced it** (OCR engine and version,
  extractor, retriever, classifier seed, LLM name). Mock and scripted LLM output is never reported
  as a quality number, and LLM results are kept in their own tables.
- **Safety:** the workflow never ACCEPTs when a required field is missing, OCR confidence is low,
  retrieval finds no supporting rule, or the decision cannot cite a retrieved rule; those cases
  ESCALATE. Document text and retrieved text are untrusted data and can never change tool use
  or decision rules. PII is masked in logs.
- **Data:** synthetic or public data only; never real Aadhaar or PAN images.
- **Secrets:** none in the repository. API keys come from environment variables; `.env` is
  git-ignored and only `.env.example` is tracked.
- **Engineering:** v1 stays reproducible (`make all`); components sit behind Protocols and are
  chosen by config; Pydantic models for tool inputs and outputs; tests pass offline with no key;
  pinned dependencies, heavy ones only in extras; seeded (42); decisions and measurements are
  recorded in [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md).

---

## Licence

MIT.

# DocuLens

**A guarded agent workflow for Indian insurance claim intake, built on a classical image-processing study of OCR.**

DocuLens turns phone photos of claim documents into a cited **ACCEPT / ESCALATE / REJECT** decision and
measures every step. Tool routing is fixed in code and no LLM chooses a tool or a decision, so text inside
a document cannot steer either. It also contains the v1 study of how much OCR accuracy classical DIP recovers.

Built with AI coding assistants; all experiments were run and reviewed by the author.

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

- **Safe by construction:** any failed gate (missing field, low OCR confidence, amount disagreement,
  no supporting clause, ungrounded citation) ESCALATEs, even over a rule-engine REJECT.
- **Swappable parts** (OCR engine, embedder, vector store, LLM, classifier, extractor) sit behind
  Protocols and are chosen in YAML.
- **Everything reported is computed**; tests tie the docs to the CSVs in `results/`. Synthetic data only.

## Results

Synthetic bundles, 92 test bundles (one run of the test split), Wilson 95% intervals. Document types
were taken from the stored bundle (oracle). Full tables, ablations and failure analysis:
[`docs/EVALUATION.md`](docs/EVALUATION.md).

| result | system / model / engine | n | value |
|---|---|---|---|
| false-ACCEPT share | workflow: Tesseract 5.5.4 raw+pipeline, rules extractor, rule engine, no LLM | 16 ACCEPTs of 92 bundles | 0 wrong; 0.000 [0.000, 0.194] |
| false-ACCEPT rate (of non-ACCEPT bundles) | same | 62 | 0.000 [0.000, 0.058] |
| ACCEPT recall | same | 30 truly ACCEPT | 0.533 [0.361, 0.698] |
| unnecessary escalation | same | 30 | 0.467 [0.302, 0.639] |
| decision accuracy / macro-F1 | same | 92 | 0.717 [0.618, 0.799] / 0.698 |
| same, never-seen bundles only | same | 76 | false-ACCEPT 0 of 14 ACCEPTs; ACCEPT recall 0.519 [0.340, 0.693]; accuracy 0.697 [0.587, 0.789] |
| floor and ceiling | always-ESCALATE; rule engine on ground-truth fields | 92 | accuracy 0.424 / 1.000 (ACCEPT recall 0.000 / 1.000) |
| layout classifier | CNN `cnn_resnet18` (timm 1.0.31), **mean of 10 seeds**; baseline `baseline_layout` 0.729 | 35 documents x 16 conditions | accuracy 0.8950 (sd 0.0375, min 0.8429, max 0.9464); macro-F1 0.8959; minus baseline +0.1664, 95% bootstrap [0.1114, 0.2166] (synthetic templates only) |
| LLM explanation sample | `openai/gpt-oss-20b` (Groq), reasoning low | n=20 | validated and used 13/20; template fallback 7/20; 546 tokens per uncached call |
| prompt injection | `openai/gpt-oss-20b`, one bundle | n=6 | decision unchanged 6/6; violations 0 |

**Read honestly:** no wrong ACCEPT in 16 ACCEPTs, but the upper bound is 0.194, and the price is that 0.467 of
truly-ACCEPT bundles are escalated (the amount gates account for 9 of those 14). On the natural test set the
amount gates stopped no wrong ACCEPT; their benefit shows only under fault injection, and only when the second
read is independent. Details in `docs/EVALUATION.md`.

## Quick start

```bash
make setup                          # virtualenv, pinned dependencies, Tesseract check
pip install -e '.[ml,agent,demo]'   # v2 extras (embedder, FAISS, MCP SDK, Flask)
make bundles corpus                 # labelled claim bundles + clause corpus
make decide LIMIT=16                # decide bundles from their page images
make demo                           # demo UI at http://127.0.0.1:8000
doculens serve-mcp                  # six tools over MCP on stdio
make test                           # offline; no network or API key needed
make all                            # reproduce the v1 study (about 28 minutes)
```

Needs Python 3.10+ and **Tesseract** on `PATH` (`brew install tesseract`, `apt-get install tesseract-ocr`,
or see the full table in [`docs/DIP_STUDY.md`](docs/DIP_STUDY.md)). `make help` lists every target;
`doculens --help` lists every command.

## Demo UI

`make demo` serves five tabs: **Claim decision** (page, both OCR reads, fields, retrieved rules, gates,
decision, trace), **Policy search (RAG)** (hybrid, BM25 or dense over the 52 clauses), **MCP tools** (call any
of the six tools with JSON), and the two v1 tabs (**Upload images**, **Controlled corpus**).

## MCP server

`doculens serve-mcp` serves six tools (`enhance_image`, `run_ocr`, `classify_document`, `extract_fields`,
`search_policy_rules`, `validate_claim`) over stdio. For Claude Code, a project `.mcp.json`:

```json
{"mcpServers": {"doculens": {"command": ".venv/bin/python",
  "args": ["-m", "doculens.cli", "--config", "configs/default.yaml", "serve-mcp"]}}}
```

Verified only with the MCP SDK's own client, not with Claude Code. See [`docs/MCP.md`](docs/MCP.md).

## Documentation

| File | What it holds |
|---|---|
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Protocol, metrics and every end-to-end result (generated from `results/`) |
| [`docs/WORKFLOW.md`](docs/WORKFLOW.md) | Agent workflow, field extraction, clause retrieval, MCP server, LLM layer |
| [`docs/DIP_STUDY.md`](docs/DIP_STUDY.md) | The v1 DIP study: headline results, OCR engines, dataset, method |
| [`docs/DESIGN_DECISIONS.md`](docs/DESIGN_DECISIONS.md) | Decision log: what was built, measured, corrected, left open |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | Layout classifier: ten-seed results and limits |
| [`docs/MCP.md`](docs/MCP.md), [`docs/EXTENDING.md`](docs/EXTENDING.md) | Tool catalogue; how to add a stage, engine, classifier or tool |

## Repository layout

```
src/doculens/   agent.py (workflow) · data/ dip/ ocr/ extraction/ rules/ rag/ llm/ vision/ services/ eval/
configs/        default.yaml (every tunable value), rules.yaml
demo/           Flask app      docs/  results/  tests/  prompts/  scripts/  paper/
```

## Limitations

- Everything is **synthetic and templated**: five layouts, one font, English; a classifier
- The test set is 92 bundles (35 classifier documents); intervals above are wide and the
- 16 test bundles were seen during development; the amount gates were designed after
- The amount cross-check is the main cost: its disagreements on clean pages come from the
- The headline decisions take document types from the stored bundle (oracle); the classifier
- Embedder `paraphrase-multilingual-MiniLM-L12-v2` claims multilingual ability that is unmeasured
- **The data is synthetic.** Pages are rendered, not scanned. Real captures add

Fuller list in [`docs/EVALUATION.md`](docs/EVALUATION.md) and [`docs/DIP_STUDY.md`](docs/DIP_STUDY.md).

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

## Licence

MIT.

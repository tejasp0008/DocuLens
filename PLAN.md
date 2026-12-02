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

- [ ] Synthetic Indian KYC and claim document types generated with exact ground-truth JSON, seeded from 42; synthetic only, never real Aadhaar or PAN images
- [ ] A policy-wording corpus with stable chunk ids and a citable `source` for every passage
- [ ] A labelled set of claim scenarios: expected decision (ACCEPT / ESCALATE / REJECT) and the rule each decision must cite
- [ ] Train/val/test split fixed and recorded before any tuning; no scenario in more than one split
- [ ] Tests cover generation determinism and manifest schema, offline; v1 corpus hashes unchanged

## Session 2 — LLM layer

- [ ] `LLMClient` Protocol with a config-selected implementation; `MockLLM` is the default in tests
- [ ] Pydantic models for request and response; structured output validated, with a bounded retry on schema failure
- [ ] API keys read only from environment variables; `.env` gitignored; the suite passes with no key and no network
- [ ] Model id, token counts and latency recorded on every call and carried into results rows
- [ ] Prompt templates versioned in the repo, not inlined in call sites

## Session 3 — Learned vision

- [ ] Document classifier behind a Protocol, chosen by config; trained on train, selected on val, reported on test only
- [ ] A trivial baseline (majority class) reported beside it, so the gain is attributable
- [ ] Heavy dependencies live in the `ml` extra; the core install is unaffected and tests skip cleanly when it is absent
- [ ] Per-type pipeline routing driven by config, not by a code branch
- [ ] `OCREngine` widened with `read_detailed(img) -> OCRResult` carrying the text, the mean confidence, and per-word boxes with per-word confidence; `read(img) -> str` kept as a thin wrapper over it so every v1 caller and test is unchanged

## Session 4 — Field extraction

- [ ] One or more `FieldExtractor` implementations behind the existing Protocol, chosen by config
- [ ] Pydantic models for extracted fields, carrying confidence and the evidence (bbox or transcript span)
- [ ] Field-level exact-match accuracy as a sibling of `metrics.score`, written long-format
- [ ] Scored against the generator's `<doc_id>.json` supervision, with a per-field breakdown
- [ ] Missing and low-confidence fields represented explicitly, never silently dropped, using the per-word confidence `read_detailed` provides from Session 3 — Session 7 depends on this

## Session 5 — RAG

- [ ] `Embedder` and `VectorStore` Protocols, config-selected, with a deterministic offline default
- [ ] `Retriever.search` returns `RetrievedChunk` with `source` always populated for citation
- [ ] Retrieval quality measured (recall@k and MRR) on the labelled scenarios; numbers written to `results/`
- [ ] Index build reproducible and cached; no network at test time
- [ ] Retrieved text treated as untrusted data, with a prompt-injection fixture proving it cannot redirect tool use

## Session 6 — MCP server

- [ ] The six tools in `services.base.PLANNED_TOOLS` exposed, each a thin wrapper over already-tested code
- [ ] Pydantic input and output models per tool; schema violations returned as tool errors, not raised
- [ ] Server starts and lists its tools in a test, offline
- [ ] No reimplementation: `enhance_image` and `run_ocr` call `Pipeline` and `OCREngine` directly
- [ ] Tool catalogue and run instructions documented in `docs/`

## Session 7 — Agent

- [ ] Agent loop emits a Pydantic `Decision` carrying the cited evidence it relied on
- [ ] The four ESCALATE rules from CLAUDE.md enforced and unit-tested one by one
- [ ] Injection tests prove document and retrieved text cannot alter tool use or decision rules
- [ ] Fully deterministic under `MockLLM`, with the complete tool-call trace recorded
- [ ] PII masked in every log line the loop emits

## Session 8 — Evaluation

- [ ] End-to-end evaluation over the labelled scenarios: decision accuracy, escalation rate, citation validity
- [ ] Every number labelled with the model, OCR engine and retriever that produced it
- [ ] Long-format results and a generated report, through the same reporting path as v1
- [ ] Ablations: no-RAG, no-DIP, no-classifier, so each subsystem's contribution is attributable
- [ ] v1 numbers re-reproduced unchanged in the same run

## Session 9 — Packaging and demo

- [ ] `make all` still reproduces v1; new make targets cover the v2 paths
- [ ] `ml`, `agent` and `demo` extras install cleanly; the core install stays light
- [ ] Demo is the existing Flask app in `demo/app.py`, extended in place — no Streamlit — showing the whole trace: stages, OCR, fields, retrieved rules, decision and citations
- [ ] README and `docs/` updated; `.env.example` only, no secrets
- [ ] Full suite green offline and ruff clean

---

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

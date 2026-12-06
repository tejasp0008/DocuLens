# Extending DocuLens

This project deliberately stops at *classical preprocessing + OCR + measurement*.
The longer-term system it is a foundation for — a document-understanding agent with
RAG over policy rules, exposed as MCP tools — is **not implemented here**. What *is*
here is the set of seams it plugs into.

This document says, for each planned piece, exactly where it attaches and what it
must not require you to change.

---

## The design rules that make this possible

1. **Pipelines live in YAML, not in code.** A pipeline is an ordered list of
   `{stage, params}` entries in `configs/default.yaml`. Nothing imports a pipeline
   by name.
2. **Everything interchangeable is behind a registry or a Protocol.** Stages
   (`STAGE_REGISTRY`), degradations (`DEGRADATION_REGISTRY`), OCR engines
   (`OCREngine`), extractors (`FieldExtractor`), retrievers (`Retriever`).
3. **Pure functions take images and strings, not paths.** `Pipeline.__call__`,
   `OCREngine.read`, `evaluate_image` and `metrics.score` make no filesystem
   assumptions, so a tool call or an agent step can invoke them directly. The only
   side-effecting method in the DIP layer is `Pipeline.run_saving_stages`.
4. **Results are tidy long-format rows.** Every table and chart is a `groupby` of
   `results/results_long.csv`, so a new method is a new value in the `method`
   column — not a new code path in the reporting layer.

---

## 1. Adding a DIP stage

**Touches:** `src/doculens/dip/stages.py`, `src/doculens/dip/registry.py`, the config.

```python
class UnsharpMaskStage(BaseStage):
    name: ClassVar[str] = "unsharp_mask"

    def __init__(self, radius: int, amount: float) -> None:
        require_odd_positive(self.name, "radius", radius)
        super().__init__(radius=int(radius), amount=float(amount))

    def apply(self, image: Image) -> Image:
        blurred = cv2.GaussianBlur(image, (self._params["radius"],) * 2, 0)
        return cv2.addWeighted(
            image, 1 + self._params["amount"], blurred, -self._params["amount"], 0
        )
```

Register it (`STAGE_REGISTRY[UnsharpMaskStage.name] = UnsharpMaskStage`, or call
`register_stage`), then use it in a pipeline:

```yaml
pipelines:
  pipeline_sharpen:
    - stage: grayscale
    - stage: unsharp_mask
      params: {radius: 5, amount: 0.8}
```

Add `pipeline_sharpen` to `eval.methods` and it appears in every table, chart and
the ablation automatically. **No evaluation or reporting code changes.**

Note that stage constructors take explicit keyword arguments on purpose: an
unknown key in the YAML raises at config-load time rather than being silently
dropped.

---

## 2. Adding an OCR engine (TrOCR, Surya, ...)

**Touches:** a new file in `src/doculens/ocr/`, `OCR_ENGINES` in `config.py`,
and one branch in `ocr/registry.py`.

> PaddleOCR is already implemented, in `src/doculens/ocr/paddle_engine.py`.
> Read it as the worked example: it shows the lazy optional import, the
> confidence rescaling and the granularity declaration described below.

The evaluation runner never imports Tesseract — it is handed an `OCREngine`:

```python
# src/doculens/ocr/trocr_engine.py
@dataclass(frozen=True)
class TrOCREngine:
    name: str = "trocr"
    model_id: str = "microsoft/trocr-base-printed"

    def read(
        self, image: np.ndarray
    ) -> str: ...  # must return "" rather than raise when nothing is legible
```

Then add the name to `OCR_ENGINES` in `config.py` (a typo still fails loudly at
config load) and add a branch to `build_engine` in `ocr/registry.py`. Import the
dependency **inside** that branch, not at module scope, so the core install
keeps working without the `ml` extra. `runner.py`, `metrics.py`, `ablation.py`,
`failures.py` and `report.py` are untouched.

Three things a new engine must get right, all learned from PaddleOCR:

1. **`read` is a wrapper over `read_detailed`, never a second implementation.**
2. **Rescale confidence to 0-100.** Tesseract reports 0-100 and PaddleOCR 0-1.
   A threshold configured once has to mean the same thing whichever engine is
   selected, so the conversion belongs in the engine, not in the caller.
3. **Declare your granularity.** If the engine detects lines rather than words,
   set `granularity="line"` and return line boxes. Splitting a line box into
   per-word boxes to look uniform would be inventing coordinates the model
   never produced.

**The conclusions did change, but not in the direction guessed here.** This
section used to predict that a learned recogniser trained on photographs might
do *better* on the raw image than on a binarised one. The comparison has since
been run over 1152 OCR calls, and it did not hold:

| method | CER | field accuracy |
| --- | --- | --- |
| `tesseract_pipeline_full` | 0.0089 | 0.7672 |
| `tesseract_raw` | 0.0749 | 0.8790 |
| `paddleocr_raw` | 0.1704 | 0.8480 |
| `paddleocr_pipeline_full` | 0.2259 | 0.7480 |

PaddleOCR was worse than Tesseract on raw input, not better, and the pipeline
hurt it *more* than it hurt Tesseract — a further 5.5 CER points. The half of
the prediction that did hold is that preprocessing is not free: raw Tesseract
beats the pipeline on field accuracy by 11.2 points, because the pipeline
erases decimal points. See docs/DESIGN_DECISIONS.md for the numbers and for what they imply
about which transcript the agent should trust.

`doculens eval-ocr` runs it: every installed engine against raw and
preprocessed input, on the test split, into `results/ocr_long.csv` in the same
long format as `results_long.csv`. It writes a separate file on purpose —
`results_long.csv` is a committed artefact that `make all` must reproduce byte
for byte, and appending another engine's rows to it would make that claim
untestable.

**Measure the cost before running the job.** `doculens eval-ocr --probe N`
times N real full-size images per method, reports seconds per call with CPU and
peak RSS, and projects the selected scope from the real number of OCR calls
(images × methods). A new engine that is an order of magnitude slower than
Tesseract changes the shape of the evaluation, not just its runtime, and the
projection is how that is discovered before an hour is spent rather than after.

**Any engine slow enough to need it gets resumability for free.** The harness
appends every completed call to a checkpoint under `outputs/ocr_eval/` and
skips it on restart. The resume key is
`(doc_id, degradation, level, method, engine_version)` — the version is in
there so bumping your engine re-runs its rows instead of mixing two builds'
numbers into one mean. Two obligations fall on a new engine:

1. **`version()` must change when the recogniser changes.** A constant string
   would let an upgrade pass unnoticed through a resumed run.
2. **Raise `OCRError`, do not return junk, when a page cannot be read.** The
   harness records a failed or timed-out call as a row carrying a `status` and
   no metrics. An engine that returns `""` instead would be scored as having
   read a blank page, which is a CER of 1.0 reported as a measurement.

The per-call timeout (`--timeout`) is a guard against a wedged run, not a
deadline: it is a `SIGALRM`, so it aborts a subprocess engine like Tesseract
promptly but can only interrupt an in-process engine like PaddleOCR when it
next returns to the interpreter. Do not rely on it to bound a single call.

**Store the transcript, always.** The harness writes every call's raw text and
mean confidence to `outputs/ocr_eval/<label>.transcripts.jsonl`, and
`eval-ocr --rescore` recomputes CER, WER and field accuracy from it against the
references currently on disk without constructing an engine. This is not a
convenience. A metric can be wrong for a reason that has nothing to do with the
recogniser — when the generator's wall-clock defect was fixed, every CER in
flight had been computed against a reference text describing a different
document. v1's runner stored its transcripts and so could be re-scored and
cleared; `eval-ocr` did not, and 247 completed calls were lost. A new engine
gets this for free, but `read_detailed` must return the text it actually
produced rather than a reconstruction, or the stored transcript is not evidence
of anything.

---

## 2a. The widened OCR interface

`OCREngine` carries two reading methods and a version:

```python
class OCREngine(Protocol):
    name: str

    def read(self, image) -> str: ...
    def read_detailed(self, image, include_words: bool = True) -> OCRResult: ...
    def version(self) -> str: ...
```

`OCRResult` is a Pydantic model: the transcript, `mean_confidence` on 0-100,
`words` as `WordBox` entries with `(left, top, width, height)` and a per-entry
confidence, plus `engine`, `engine_version` and `granularity`.

Two details that look like style and are not:

**`read` is a thin wrapper, and `include_words` is why it can be.** For
Tesseract the transcript comes from `image_to_string` and the geometry from a
second `image_to_data` pass. Making `read` always collect words would double
the cost of every call in the v1 evaluation for data it immediately discards,
so the wrapper passes `include_words=False` and `read` stays exactly as
expensive as it was.

**The transcript is never rebuilt from the word boxes.** That would be the tidy
way to make `read_detailed` the single source, and it would be wrong:
Tesseract's layout analysis puts line breaks and spacing into the string form
that the word table cannot reproduce, and every CER number in `results/` was
computed against the string form. Deriving the text from boxes would silently
change every historical result while every test still passed.

**`mean_confidence` is `None`, not `0.0`, when nothing was measured.** "Not
measured" and "measured, and terrible" are different claims, and the agent's
"unreadable document" rule has to tell them apart.

## 3. Document classification (CNN / ViT)

**Attaches to:** the `doc_type` the generator already writes to the manifest and to
each `<doc_id>.json`.

The corpus is already labelled: `data/manifest_clean.csv` has a `doc_type` column
and a train/val/test split that was fixed before any tuning. A classifier can be
trained on `train`, selected on `val`, and reported on `test` without regenerating
anything.

The payoff is a **per-type pipeline**: an invoice (dense numeric columns) and a
claim form (sparse label/value lines) do not want identical preprocessing. The
hook is one function that maps a predicted type to a pipeline name already in the
config — no new machinery.

---

## 4. Field extraction

**Interface:** `doculens.extraction.base.FieldExtractor` (stub).

Two inputs already exist:

- **Supervision.** `generate_corpus` writes `<doc_id>.json` with the exact
  `{key: value}` fields for every document. Nothing in the current evaluation reads
  it; it exists for this step.
- **Regions.** `dip.segmentation.segment_field_regions` returns label and value
  boxes (verified to separate the two columns cleanly — see
  `results/figures/segmentation_regions.png`).

A first implementation can be regular expressions over the transcript; a second can
pair each label region with the value region to its right and OCR only that crop,
which is usually far more accurate than parsing a whole-page transcript.

Metric to add: field-level exact-match accuracy, as a sibling of `metrics.score`.

---

## 5. RAG over policy rules

**Interface:** `doculens.rag.base.Retriever` (stub).

Nothing in the current codebase depends on this, by design. A retriever needs a
corpus of policy wordings, a chunker, an index (vector, BM25 or hybrid) and a
`search(query, top_k) -> list[RetrievedChunk]`. Keep `RetrievedChunk.source`
populated: claim decisions must be able to cite the clause they relied on.

---

## 6. Agent loop and MCP server

**Interface:** `doculens.services.base.ToolService` (stub), with the planned tool
surface in `PLANNED_TOOLS`.

The MCP server **reimplements nothing**. Each tool is a thin wrapper:

| Planned MCP tool      | Wraps                                              | Status |
|-----------------------|----------------------------------------------------|--------|
| `enhance_image`       | `Pipeline.__call__` via `config.build_pipeline`     | ready  |
| `run_ocr`             | `OCREngine.read`                                    | ready  |
| `classify_document`   | future CNN/ViT classifier                           | §3     |
| `extract_fields`      | `FieldExtractor.extract`                            | §4     |
| `search_policy_rules` | `Retriever.search`                                  | §5     |
| `validate_claim`      | agent loop over the four tools above                | future |

Two of the six can be implemented today against existing, tested code. That is the
whole point of keeping `Pipeline` and `OCREngine` pure and path-free: a tool call
arrives with bytes, not a directory layout.

A sketch of the agent loop for `validate_claim`:

```
enhance_image -> run_ocr -> classify_document -> extract_fields
      -> search_policy_rules(query built from the extracted fields)
      -> LLM judges the claim against the retrieved clauses, citing them
```

---

## 7. What would need rewriting (be honest about this)

- **Multi-page documents.** Everything here assumes one page per document — the
  manifest, the ground truth and the metrics are all per-page. Multi-page would
  need a document/page distinction throughout.
- **Non-rectangular capture.** `perspective_correct` exists as a stage but the
  synthetic corpus has no projective distortion, so it is untested on real data.
- ~~**Word-level confidences and geometry.**~~ **Done.** This was listed here as a
  real interface change rather than a drop-in, and that turned out to be the right
  call: the change was small but the constraint around it was sharp. See
  *The widened OCR interface* below for what it looks like and why `read` is
  implemented the way it is.

# Workflow reference

Detail for the v2 guarded agent workflow: the decision flow, field extraction, clause retrieval, the MCP server and the LLM layer. The overview and headline results are in the [README](../README.md); every end-to-end number is in [EVALUATION.md](EVALUATION.md).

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
schemas and client configuration in [`docs/MCP.md`](MCP.md).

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
SDK's own stdio client (see [`docs/MCP.md`](MCP.md)); relative paths assume the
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

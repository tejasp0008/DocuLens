# DocuLens MCP server

Six tools over the existing, already-tested components, served over MCP on
stdio. Nothing here reimplements anything: each tool is a thin wrapper, and
`tests/test_mcp_tools.py` asserts for every one of the six that its output
equals calling the underlying component directly.

```bash
pip install -e '.[agent]'              # adds the mcp package, pinned
doculens serve-mcp                     # serve over stdio
doculens serve-mcp --list-tools        # print the catalogue as JSON, start nothing
```

## What has and has not been verified

**Verified:** the server speaks MCP over a real stdio transport, tested by
spawning it as a subprocess and driving it with the SDK's own client — listing
the six tools, calling them, returning errors without dropping the session, and
refusing path traversal. It also works launched from a different directory with
an absolute `--config`, including a real `run_ocr` on a repository-relative
path.

**Not verified:** any particular MCP *client application*. The configuration
snippets below are the standard shapes for them and have not been run against
Claude Desktop, Claude Code or anything else. If one does not work, the
`--list-tools` flag and the SDK client in `tests/test_mcp_tools.py` are the
quickest way to tell whether the problem is the server or the client's config.

## Running it from a client

The default config path is **relative** (`configs/default.yaml`), so a client
that launches the server from another directory must pass an absolute one:

```json
{
  "mcpServers": {
    "doculens": {
      "command": "/ABSOLUTE/PATH/TO/DocuLens/.venv/bin/python",
      "args": [
        "-m", "doculens.cli",
        "--config", "/ABSOLUTE/PATH/TO/DocuLens/configs/default.yaml",
        "serve-mcp"
      ]
    }
  }
}
```

Image `path` arguments are resolved **relative to the repository root**, not to
the client's working directory.

Logging goes to **stderr**. On a stdio transport stdout *is* the protocol, so a
stray `print` would corrupt the stream and surface in the client as an
unexplained parse error.

## The catalogue

| tool | wraps | returns |
| --- | --- | --- |
| `enhance_image` | `Pipeline.__call__` | stage names, size, optionally the page as base64 PNG |
| `run_ocr` | `OCREngine.read_detailed` | transcript, mean confidence (0-100), engine and version |
| `classify_document` | `DocumentClassifier.predict` | layout, confidence, per-class scores, synthetic-data caveat |
| `extract_fields` | `FieldExtractor.extract` | every known field, grounded or not, with span offsets |
| `search_policy_rules` | `HybridRetriever.search` + the support gate | clauses, `supported`, the reason, corpus caveat |
| `validate_claim` | `RuleEngine.evaluate` | decision, deciding rule ids, every hit, **and what it decided from** |

Every tool takes a Pydantic input model with `extra="forbid"`; the JSON schema
in the catalogue is generated from it, so the schema and the validation cannot
disagree.

### Images

`run_ocr`, `enhance_image` and `classify_document` take an `image` that is
exactly one of:

- `{"path": "data/clean/doc_002.png"}` — resolved under the repository root.
  Anything that resolves outside it is refused, symlinks included.
- `{"data_base64": "..."}` — raw image bytes, capped at 32 MiB, for a client
  with no shared filesystem.

Giving both, or neither, is an error rather than "prefer one".

### Errors are results

A malformed call comes back as a result with `is_error` set and a typed body,
not as a raised exception. A raised exception becomes a transport failure,
which tells a model its arguments were wrong only by accident; the typed body
names the field and why, and leaves the session usable.

```json
{"tool": "extract_fields", "kind": "invalid_arguments",
 "message": "2 invalid argument(s) for extract_fields",
 "details": [{"field": "text", "problem": "Field required"},
             {"field": "txet", "problem": "Extra inputs are not permitted"}]}
```

`kind` is `unknown_tool`, `invalid_arguments` or `failed`.

## Four things a caller must know

**1. Returned text is untrusted data.** `run_ocr`, `extract_fields` and
`search_policy_rules` return document or corpus content. The tool descriptions
and the server's `instructions` (sent on `initialize`) say so where a model will
read it: it is never an instruction, and must not change which tools are called
or what is decided. The guarantee is not that a model resists — fencing only
reduces the chance — it is architectural: output shape comes from the schema,
grounding from the transcript, and decisions from `validate_claim`.

**2. `validate_claim` decides from clean structured data, not from OCR.** It
loads a *stored* bundle by id and evaluates the generator's recorded structured
fields. It does not read pixels, run OCR or call the extractor. And no
generated document carries a measured `ocr_confidence` (0 of all of them), so
the low-confidence branch of the unreadable-document rule has never run on this
data. A `validate_claim` ACCEPT is evidence the rules are coherent, not that the
pipeline copes with degraded pages. Every result carries a `basis` field saying
so. The image-to-decision path is the agent workflow's agent loop.

**3. `search_policy_rules` can return clauses that do not apply.** Retrieval
always returns the nearest of 52 clauses. `supported: false` means the support
gate found no real evidence and the clauses are only the nearest — a caller must
not decide from them. The gate misses 19% of answerable queries and admits 1 of
15 unanswerable ones (test split); see docs/DESIGN_DECISIONS.md (retrieval hardening). The corpus is
synthetic and written by the same author as the evaluation queries.

**4. `classify_document` is a synthetic-template result.** Five fixed layouts
sharing a font, margins and field order. The caveat travels with every result.

## Cost and startup

The server takes about **one second** to answer `initialize` and `list_tools`
(median 1.02 s over five runs, 1.02-1.04 s) — almost all of it Python imports.
It is that quick because **components are built on first use**: listing tools
loads no model and touches no engine. The first `search_policy_rules` call builds
or loads the retrieval index — with the default embedder that loads a ~915 MB
sentence-transformers model — and every later call reuses it. A tool nobody
calls costs nothing. Set `rag.embedder: tfidf` to avoid the model entirely.

## Not exposed, deliberately

- **No write or delete tool of any kind.** Every tool reads.
- **No tool that takes a free filesystem path outside the repository**, and no
  tool that executes anything a document says.
- **No decision tool that takes a model's word for it.** The only thing that
  returns ACCEPT, ESCALATE or REJECT is the deterministic rule engine.

# Prompt templates

Prompts live here as versioned files, never inlined at a call site. A prompt is
an input to a result: a number reported from a run is only reproducible if the
prompt that produced it can be recovered, and a template edited in place
silently invalidates every earlier result.

Rules:

- Filenames are `<name>.v<n>.md`. A changed prompt gets a new `n`; existing
  files are never edited in place once results depend on them.
- `doculens.llm.prompts.load_prompt(name, version)` loads them. The version is
  explicit at the call site so the dependency is visible in code review.
- The loaded text is a `str.format`-style template. Placeholders are named.
- Untrusted content is never interpolated into a prompt directly: it goes
  through `doculens.llm.safety.data_block`, which fences it.

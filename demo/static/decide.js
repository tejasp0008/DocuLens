"use strict";
// Claim-decision tab: shows what the guarded workflow read, extracted, retrieved,
// decided and traced. Text from documents is inserted with textContent only.
(function () {
  const $ = (id) => document.getElementById(id);
  const el = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  const table = (head, rows) => {
    const t = el("table", undefined, "results");
    const tr = el("tr");
    head.forEach((h) => tr.appendChild(el("th", h)));
    t.appendChild(tr);
    rows.forEach((r) => {
      const row = el("tr");
      r.forEach((c) => row.appendChild(el("td", String(c))));
      t.appendChild(row);
    });
    return t;
  };

  function show(view) {
    ["upload", "corpus", "decide", "rag", "mcp"].forEach((v) => {
      const section = $("view-" + v), tab = $("tab-" + v);
      if (!section || !tab) return;
      section.hidden = v !== view;
      tab.classList.toggle("active", v === view);
      tab.setAttribute("aria-selected", String(v === view));
    });
  }
  $("tab-decide").addEventListener("click", async () => {
    show("decide");
    if ($("bundle").options.length) return;
    const bundles = await (await fetch("/api/bundles")).json();
    bundles.forEach((b) => {
      const o = el("option", `${b.bundle_id} (${b.split}, label ${b.expected})`);
      o.value = b.bundle_id;
      $("bundle").appendChild(o);
    });
  });
  $("tab-upload").addEventListener("click", () => show("upload"));
  $("tab-corpus").addEventListener("click", () => show("corpus"));

  $("decide-run").addEventListener("click", async () => {
    const out = $("decide-out");
    out.replaceChildren();
    $("decide-status").textContent = "Running the workflow (first run loads the retrieval model)...";
    const response = await fetch("/api/decide/" + $("bundle").value);
    const d = await response.json();
    if (d.error) { $("decide-status").textContent = d.error; return; }
    $("decide-status").textContent = d.engine;

    out.appendChild(el("h2", `Decision: ${d.decision}`));
    out.appendChild(el("p", `Rule engine said ${d.rule_decision}; deciding rules: ${d.rule_ids.join(", ") || "none"}; cites: ${d.cited_rule_ids.join(", ")}.` +
      (d.escalated_by.length ? ` Escalated by: ${d.escalated_by.join(", ")}.` : "")));
    out.appendChild(el("p", `${d.explanation.text}  [${d.explanation.source}]`));

    d.documents.forEach((doc) => {
      out.appendChild(el("h3", `${doc.doc_id} (${doc.kind}) — primary read: ${doc.used}`));
      if (doc.image) { const img = el("img"); img.src = "data:image/png;base64," + doc.image; img.style.maxWidth = "380px"; out.appendChild(img); }
      Object.entries(doc.reads).forEach(([mode, r]) => {
        out.appendChild(el("h4", `${mode} OCR — ${r.engine}, mean confidence ${Number(r.confidence).toFixed(1)}`));
        out.appendChild(el("pre", r.text));
      });
      out.appendChild(table(["field", "value", "grounded", "span"],
        doc.fields.map((f) => [f.key, f.value, f.grounded, f.span_start === null ? "-" : `${f.span_start}-${f.span_end}`])));
    });

    out.appendChild(el("h3", "Retrieved rules"));
    d.retrieval.forEach((r) => {
      out.appendChild(el("p", `query: ${r.query} — supported: ${r.supported}`));
      out.appendChild(table(["clause", "score"], r.clauses.map((c) => [c.clause_id, Number(c.score).toFixed(4)])));
    });
    out.appendChild(el("h3", "Safety gates"));
    out.appendChild(table(["gate", "passed", "detail"], d.gates.map((g) => [g.name, g.passed, g.detail])));
    out.appendChild(el("h3", "Trace (PII-masked)"));
    out.appendChild(el("pre", d.trace.map((e) => JSON.stringify(e)).join("\n")));
  });

  // ---- Policy search (RAG): the search_policy_rules tool with a retriever switch.
  $("tab-rag").addEventListener("click", () => show("rag"));
  $("rag-run").addEventListener("click", async () => {
    const out = $("rag-out");
    out.replaceChildren();
    $("rag-status").textContent = "Searching (the first search loads the embedding model)...";
    const args = { query: $("rag-query").value, top_k: Number($("rag-k").value), retriever: $("rag-retriever").value };
    const r = await (await fetch("/api/mcp/call", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: "search_policy_rules", arguments: args }) })).json();
    if (r.kind) { $("rag-status").textContent = `${r.kind}: ${r.message}`; return; }
    $("rag-status").textContent = `retriever: ${r.retriever} | supported: ${r.supported} (${r.support_reason})`;
    out.appendChild(table(["clause", "score", "text (untrusted corpus text)"], r.clauses.map((c) => [c.clause_id, Number(c.score).toFixed(4), c.text.slice(0, 220)])));
    out.appendChild(el("p", r.caveat, "hint"));
  });

  // ---- MCP tools: list the catalogue, call any tool with JSON arguments.
  const EXAMPLES = {
    search_policy_rules: { query: "claim filed after policy expiry", top_k: 3 },
    extract_fields: { doc_type: "invoice", text: "Invoice Number: INV/2025/88035\nInvoice Date: 23/11/2025\n" },
    validate_claim: { bundle_id: "bundle_038" },
    run_ocr: { image: { path: "data/clean/doc_002.png" } },
    classify_document: { image: { path: "data/clean/doc_002.png" } },
    enhance_image: { image: { path: "data/clean/doc_002.png" }, pipeline: "pipeline_full", return_image: false },
  };
  let tools = [];
  const pick = () => {
    const tool = tools.find((x) => x.name === $("mcp-tool").value);
    if (!tool) return;
    $("mcp-desc").textContent = tool.description;
    $("mcp-schema").textContent = JSON.stringify(tool.input_schema, null, 2);
    $("mcp-args").value = JSON.stringify(EXAMPLES[tool.name] || {}, null, 2);
  };
  $("tab-mcp").addEventListener("click", async () => {
    show("mcp");
    if (tools.length) return;
    tools = await (await fetch("/api/mcp/tools")).json();
    tools.forEach((x) => { const o = el("option", x.name); o.value = x.name; $("mcp-tool").appendChild(o); });
    pick();
  });
  $("mcp-tool").addEventListener("change", pick);
  $("mcp-run").addEventListener("click", async () => {
    let args;
    try { args = JSON.parse($("mcp-args").value || "{}"); } catch (e) { $("mcp-out").textContent = "Arguments are not valid JSON: " + e.message; return; }
    $("mcp-out").textContent = "Calling...";
    const r = await (await fetch("/api/mcp/call", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: $("mcp-tool").value, arguments: args }) })).json();
    $("mcp-out").textContent = JSON.stringify(r, null, 2);
  });
})();

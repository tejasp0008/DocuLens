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
    ["upload", "corpus", "decide"].forEach((v) => {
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
})();

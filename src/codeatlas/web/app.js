"use strict";
// CodeAtlas UI — plain JS, no build step. Every server string is escaped before it touches the DOM.

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const BUSY = new Set(["queued", "cloning", "chunking", "embedding"]);

const state = { repos: [], mode: "hybrid", last: null, selected: null, token: localStorage.getItem("codeatlas.token") || "" };

async function api(path, opts = {}) {
  const headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
  if (state.token) headers.Authorization = `Bearer ${state.token}`;
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401) {
    const t = prompt("This CodeAtlas server needs an API token:");
    if (t) { state.token = t.trim(); localStorage.setItem("codeatlas.token", state.token); return api(path, opts); }
  }
  const body = res.status === 204 ? null : await res.json().catch(() => ({}));
  if (!res.ok) { const e = new Error(body?.detail || `HTTP ${res.status}`); e.status = res.status; e.body = body; throw e; }
  return body;
}

// ---------------- tabs ----------------
function showTab(name) {
  $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $$(".tab").forEach((t) => t.classList.toggle("active", t.id === `tab-${name}`));
  history.replaceState(null, "", `#${name}`);
  if (name === "eval") loadEval();
}
$$(".tabs button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));

// ---------------- health ----------------
async function health() {
  const el = $("#health");
  try {
    const h = await api("/api/health");
    el.className = `health ${h.llm ? "ok" : "bad"}`;
    $(".label", el).textContent = h.llm ? h.llm_model : "LLM offline";
  } catch { el.className = "health bad"; $(".label", el).textContent = "server offline"; }
}

// ---------------- repos ----------------
async function loadRepos() {
  state.repos = await api("/api/repos");
  renderRepos();
  fillRepoSelects();
  if (state.repos.some((r) => BUSY.has(r.status))) setTimeout(loadRepos, 1500);
}

function repoLabel(r) { return r.url.replace(/^https:\/\/github\.com\//, ""); }

function fillRepoSelects() {
  const ready = state.repos.filter((r) => r.status === "ready");
  for (const sel of [$("#ask-repo"), $("#eval-repo")]) {
    const cur = sel.value || localStorage.getItem("codeatlas.repo") || "";
    sel.innerHTML = ready.length
      ? ready.map((r) => `<option value="${esc(r.id)}">${esc(repoLabel(r))}</option>`).join("")
      : `<option value="">No indexed repos yet — add one in Repos</option>`;
    if (ready.some((r) => r.id === cur)) sel.value = cur;
  }
  renderExamples();
}

function renderRepos() {
  const list = $("#repo-list");
  if (!state.repos.length) { list.innerHTML = `<p class="muted">Nothing indexed yet.</p>`; return; }
  list.innerHTML = state.repos.map((r) => {
    const busy = BUSY.has(r.status);
    const cls = r.status === "ready" ? "ready" : r.status === "error" ? "error" : "busy";
    const pct = r.status === "embedding" ? Math.round(r.progress * 100) : r.status === "ready" ? 100 : busy ? 8 : 0;
    const langs = Object.entries(r.languages || {}).map(([k, v]) => `${esc(k)} ${v}`).join(" · ");
    return `<div class="card repo">
      <div class="repo-head"><span class="repo-name" title="${esc(r.url)}">${esc(repoLabel(r))}</span>
        <span class="status ${cls}">${esc(r.status)}${r.status === "embedding" ? ` ${pct}%` : ""}</span></div>
      ${busy ? `<div class="bar"><div style="width:${pct}%"></div></div>` : ""}
      <div class="stats"><span><b>${r.n_files}</b> files</span><span><b>${r.n_chunks}</b> chunks</span>
        ${r.sha && r.sha !== "local" ? `<span>@ ${esc(r.sha.slice(0, 8))}</span>` : ""}</div>
      ${langs ? `<div class="stats">${langs}</div>` : ""}
      ${r.error ? `<div class="error">${esc(r.error)}</div>` : ""}
      <div class="repo-head"><span class="muted mono" style="font-size:11px">${esc(r.indexed_at || "")}</span>
        ${busy ? "" : `<button class="ghost" data-del="${esc(r.id)}">Remove</button>`}</div>
    </div>`;
  }).join("");
  $$("[data-del]", list).forEach((b) => b.addEventListener("click", async () => {
    if (!confirm(`Remove ${b.dataset.del} from the index?`)) return;
    await api(`/api/repos/${encodeURIComponent(b.dataset.del)}`, { method: "DELETE" });
    loadRepos();
  }));
}

$("#add-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const url = $("#add-url").value.trim();
  try { await api("/api/repos", { method: "POST", body: JSON.stringify({ url }) }); $("#add-url").value = ""; loadRepos(); }
  catch (err) { alert(err.message); }
});

// ---------------- ask ----------------
const EXAMPLES = {
  default: ["Where is the entry point and what does it do?", "How are errors reported to the user?", "How is configuration loaded?"],
  pallets__click: ["How are command line options turned into Python values?", "What happens when a required option is missing?",
    "How does a group dispatch to its subcommands?", "How is shell completion generated?"],
  sindresorhus__ky: ["How are failed requests retried?", "How does the timeout work?", "What hooks can run before a request?"],
};
function renderExamples() {
  const id = $("#ask-repo").value;
  const ex = EXAMPLES[id] || EXAMPLES.default;
  $("#examples").innerHTML = ex.map((q) => `<button type="button">${esc(q)}</button>`).join("");
  $$("#examples button").forEach((b) => b.addEventListener("click", () => { $("#ask-q").value = b.textContent; submitAsk(); }));
}
$("#ask-repo").addEventListener("change", () => { localStorage.setItem("codeatlas.repo", $("#ask-repo").value); renderExamples(); });

$$("#mode button").forEach((b) => b.addEventListener("click", () => {
  state.mode = b.dataset.mode;
  $$("#mode button").forEach((x) => x.classList.toggle("on", x === b));
}));
$("#ask-q").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submitAsk(); });
$("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); submitAsk(); });

async function submitAsk() {
  const repo_id = $("#ask-repo").value, question = $("#ask-q").value.trim();
  if (!repo_id || !question) return;
  const btn = $("#ask-btn");
  btn.disabled = true; btn.textContent = "Thinking…";
  $("#ask-empty").classList.add("hidden");
  $("#answer").classList.remove("hidden");
  $("#ans-text").innerHTML = `<p class="muted">Retrieving and answering…</p>`;
  $("#ans-timing").innerHTML = ""; $("#ans-legend").innerHTML = "";
  $(".answer-head").classList.add("hidden");
  try {
    const res = await api("/api/ask", { method: "POST", body: JSON.stringify({
      repo_id, question, mode: state.mode, rerank: $("#opt-rerank").checked, graph: $("#opt-graph").checked }) });
    renderAnswer(res);
  } catch (err) {
    $("#ans-text").innerHTML = `<p class="error">${esc(err.message)}</p>`;
    if (err.body?.hits) renderAnswer({ ...err.body, text: "", citations: [], grounded: false, not_found: false }, err.message);
  } finally { btn.disabled = false; btn.innerHTML = "Ask <kbd>Ctrl ↵</kbd>"; }
}

// Minimal, safe markdown: escape first, then add a few constructs back.
function renderMarkdown(src) {
  const blocks = [];
  let text = esc(src).replace(/```(\w*)\n([\s\S]*?)```/g, (_, _l, code) => { blocks.push(code); return `\u0000${blocks.length - 1}\u0000`; });
  // Code spans are kept verbatim: `x[1]` is indexing, not a citation.
  const inline = (s) => s.split(/(`[^`]+`)/).map((part, i) => i % 2
    ? `<code>${part.slice(1, -1)}</code>`
    : part.replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
      .replace(/\[(\d+(?:,\s*\d+)*)\]/g, (_, nums) => nums.split(/,\s*/).map((n) => `<span class="cite" data-n="${n}">${n}</span>`).join(""))).join("");
  const out = []; let list = null;
  for (const line of text.split("\n")) {
    const m = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)/);
    if (m) { if (!list) { list = []; } list.push(`<li>${inline(m[1])}</li>`); continue; }
    if (list) { out.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line.trim()) out.push(`<p>${inline(line)}</p>`);
  }
  if (list) out.push(`<ul>${list.join("")}</ul>`);
  return out.join("").replace(/\u0000(\d+)\u0000/g, (_, i) => `<pre>${blocks[+i]}</pre>`);
}

function renderAnswer(res, errorMsg) {
  state.last = res;
  $(".answer-head").classList.remove("hidden");
  if (!errorMsg) $("#ans-text").innerHTML = renderMarkdown(res.text);
  $("#ans-config").textContent = res.config || "";
  const g = $("#ans-grounded");
  if (errorMsg) { g.textContent = "LLM unavailable — showing retrieval only"; g.className = "pill warn"; }
  else if (res.not_found) { g.textContent = "abstained: not in code"; g.className = "pill warn"; }
  else if (res.grounded) { g.textContent = `${res.citations.length} citation${res.citations.length === 1 ? "" : "s"}`; g.className = "pill good"; }
  else { g.textContent = "no citations — treat with care"; g.className = "pill warn"; }

  const t = res.timings || {};
  const parts = [["search", t.search_ms], ["rerank", t.rerank_ms], ["graph", t.graph_ms], ["llm", t.llm_ms]].filter(([, v]) => v != null);
  const total = parts.reduce((a, [, v]) => a + v, 0) || 1;
  const fmt = (v) => (v < 1000 ? `${v.toFixed(0)} ms` : `${(v / 1000).toFixed(1)} s`);
  $("#ans-timing").innerHTML = parts.map(([k, v]) => {
    const share = v / total;
    return `<div class="t-${k}" style="flex:${Math.max(share, 0.04)}" title="${k} ${fmt(v)}">${share > 0.14 ? `${k} ${fmt(v)}` : ""}</div>`;
  }).join("");
  $("#ans-legend").innerHTML = parts.map(([k, v]) => `<span><i class="t-${k}"></i>${k} ${fmt(v)}</span>`).join("");

  const cited = new Set((res.citations || []).map((c) => c.n));
  const hits = res.hits || [];
  $("#src-count").textContent = hits.length ? `· ${hits.length} chunks, ${cited.size} cited` : "";
  $("#src-list").innerHTML = hits.map((h) => `<li class="src ${cited.has(h.n) ? "cited" : ""}" data-n="${h.n}">
      <span class="n">[${h.n}]</span>
      <span><div class="q">${esc(h.qualname)}</div><div class="p">${esc(h.path)}:${h.start_line}-${h.end_line}</div></span>
      <span class="badge ${esc(h.source)}">${esc(h.source)}</span></li>`).join("") || `<li class="muted pad">No chunks retrieved.</li>`;
  $$("#src-list .src").forEach((li) => li.addEventListener("click", () => openSource(+li.dataset.n)));
  $$("#ans-text .cite").forEach((c) => c.addEventListener("click", () => openSource(+c.dataset.n)));
  const first = res.citations?.[0]?.n || hits[0]?.n;
  if (first) openSource(first);
}

// One left-to-right pass over the raw line: comments, strings, keywords. Each token is escaped on its own,
// so highlighting can never touch markup it produced itself.
const TOK = /(#.*$|\/\/.*$)|("(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?|`[^`]*`?)|\b(def|class|return|if|elif|else|for|while|import|from|as|with|try|except|finally|raise|yield|async|await|lambda|function|const|let|var|new|export|throw|catch|interface|type|extends|self|this|None|True|False|null|undefined)\b/g;
function highlight(line) {
  let out = "", last = 0;
  for (const m of line.matchAll(TOK)) {
    out += esc(line.slice(last, m.index));
    const cls = m[1] ? "com" : m[2] ? "str" : "kw";
    out += `<span class="${cls}">${esc(m[0])}</span>`;
    last = m.index + m[0].length;
  }
  return out + esc(line.slice(last));
}

async function openSource(n) {
  const res = state.last; if (!res) return;
  const h = (res.hits || []).find((x) => x.n === n); if (!h) return;
  $$("#src-list .src").forEach((li) => li.classList.toggle("sel", +li.dataset.n === n));
  const cite = (res.citations || []).find((c) => c.n === n);
  $("#viewer").classList.remove("hidden");
  $("#viewer-title").textContent = `[${n}] ${h.path}:${h.start_line}-${h.end_line}`;
  const link = $("#viewer-link");
  if (cite?.url && /^https:\/\/github\.com\//.test(cite.url)) { link.href = cite.url; link.classList.remove("hidden"); }
  else link.classList.add("hidden");
  let lines = h.code.split("\n"), start = h.start_line;
  try {
    const ctx = await api(`/api/repos/${encodeURIComponent($("#ask-repo").value)}/file?` +
      new URLSearchParams({ path: h.path, start: Math.max(1, h.start_line - 4), end: h.end_line + 4 }));
    lines = ctx.lines; start = ctx.start;
  } catch { /* fall back to the chunk text */ }
  $("#viewer-code").innerHTML = lines.map((ln, i) => {
    const num = start + i, hl = num >= h.start_line && num <= h.end_line;
    return `<span class="ln ${hl ? "hl" : ""}" data-n="${num}">${highlight(ln) || " "}</span>`;
  }).join("");
  const firstHl = $("#viewer-code .hl"); if (firstHl) firstHl.scrollIntoView({ block: "nearest" });
}

// ---------------- eval ----------------
$("#eval-repo").addEventListener("change", loadEval);
const COLORS = ["#475569", "#64748b", "#5eead4", "#60a5fa", "#a78bfa"];

async function loadEval() {
  const id = $("#eval-repo").value, body = $("#eval-body");
  if (!id) { body.innerHTML = `<p class="muted">Index a repo first.</p>`; return; }
  let r;
  try { r = await api(`/api/eval/${encodeURIComponent(id)}`); }
  catch (err) { $("#eval-meta").textContent = ""; body.innerHTML = `<div class="card pad muted">${esc(err.message)}</div>`; return; }
  $("#eval-meta").textContent = `${r.n_items} questions · ${r.n_chunks} chunks · ${r.generated_at} · dense ${r.models.dense} · rerank ${r.models.rerank}`;

  const groups = ["all", "single", "multi", "manual"].filter((g) => r.configs[0].metrics[g]?.n);
  const cols = [["recall@1", "R@1"], ["recall@5", "R@5"], ["recall@8", "R@8"], ["mrr@8", "MRR@8"]];
  const best = (g, k) => Math.max(...r.configs.map((c) => c.metrics[g]?.[k] ?? 0));
  const table = (g) => `<table class="metrics"><thead><tr><th>${esc(g)} (n=${r.configs[0].metrics[g].n})</th>
      ${cols.map(([, l]) => `<th>${l}</th>`).join("")}${g === "multi" ? "<th>all-gold@8</th>" : ""}<th>p50 ms</th><th>p95 ms</th></tr></thead><tbody>
      ${r.configs.map((c) => `<tr><td>${esc(c.name)}</td>${cols.map(([k]) => {
        const v = c.metrics[g][k]; return `<td class="${v === best(g, k) && v > 0 ? "best" : ""}">${v.toFixed(2)}</td>`; }).join("")}
        ${g === "multi" ? `<td class="${c.metrics[g]["all_gold@8"] === best(g, "all_gold@8") ? "best" : ""}">${c.metrics[g]["all_gold@8"].toFixed(2)}</td>` : ""}
        <td>${c.latency_ms.p50.toFixed(0)}</td><td>${c.latency_ms.p95.toFixed(0)}</td></tr>`).join("")}</tbody></table>`;

  const ans = r.answers ? `<div class="card answers-card">
      ${r.answers.cites_gold_rate != null ? `<div class="kpi"><div class="v">${(r.answers.cites_gold_rate * 100).toFixed(0)}%</div><div class="l">answers that cite the gold code</div></div>` : ""}
      <div class="kpi"><div class="v">${(r.answers.citation_precision * 100).toFixed(0)}%</div><div class="l">citation precision (share of citations on gold)</div></div>
      <div class="kpi"><div class="v">${(r.answers.cited_rate * 100).toFixed(0)}%</div><div class="l">answers with citations</div></div>
      <div class="kpi"><div class="v">${(r.answers.off_topic_abstention * 100).toFixed(0)}%</div><div class="l">abstained on off-topic questions</div></div>
      <div class="kpi"><div class="v">${r.answers.n}</div><div class="l">answers checked (${esc(r.answers.config)})</div></div></div>` : "";

  const names = r.configs.map((c) => c.name);
  const itemRows = r.items.map((it) => `<tr><td class="q"><span class="kind">${esc(it.kind)}</span> ${esc(it.question)}</td>
      ${names.map((n) => { const k = it.ranks[n]; return `<td class="${k === 1 ? "rank-1" : k ? "" : "rank-miss"}">${k ?? "—"}</td>`; }).join("")}</tr>`).join("");

  body.innerHTML = `${ans}
    <div class="eval-grid">
      <div class="card">${groups.map(table).join("")}
        <div class="note">Recall@k: share of gold code found in the top k chunks (a chunk counts if it overlaps the gold lines).
        all-gold@8: multi-hop questions where <i>both</i> functions are in the 8-chunk context. Every config gets the same 8-chunk budget.</div></div>
      <div class="card chart"><div class="card-title" style="padding:0 0 10px;border:0">Recall@5 (all) vs all-gold@8 (multi-hop)</div>
        ${barChart(r)}<div class="legend"><span><i style="background:#2dd4bf"></i>Recall@5</span><span><i style="background:#a78bfa"></i>all-gold@8</span></div></div>
    </div>
    <div class="card"><div class="card-title">Per question: rank of the first gold chunk</div>
      <div class="items"><table class="metrics"><thead><tr><th>question</th>${names.map((n) => `<th>${esc(n)}</th>`).join("")}</tr></thead>
      <tbody>${itemRows}</tbody></table></div></div>`;
}

function barChart(r) {
  const W = 520, rowH = 46, pad = 150, H = r.configs.length * rowH + 10;
  const x = (v) => pad + v * (W - pad - 40);
  const bars = r.configs.map((c, i) => {
    const y = i * rowH + 6, a = c.metrics.all["recall@5"] || 0, m = c.metrics.multi?.["all_gold@8"] ?? 0;
    return `<text x="0" y="${y + 20}" fill="#dbe4ee" font-family="monospace" font-size="12">${esc(c.name)}</text>
      <rect x="${pad}" y="${y + 4}" width="${x(a) - pad}" height="15" rx="3" fill="#2dd4bf"/>
      <text x="${x(a) + 6}" y="${y + 16}" fill="#8293a6" font-family="monospace" font-size="11">${a.toFixed(2)}</text>
      <rect x="${pad}" y="${y + 22}" width="${x(m) - pad}" height="15" rx="3" fill="#a78bfa"/>
      <text x="${x(m) + 6}" y="${y + 34}" fill="#8293a6" font-family="monospace" font-size="11">${m.toFixed(2)}</text>`;
  }).join("");
  const grid = [0, 0.25, 0.5, 0.75, 1].map((v) => `<line x1="${x(v)}" x2="${x(v)}" y1="0" y2="${H}" stroke="#222c38"/>`).join("");
  return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Retrieval comparison chart">${grid}${bars}</svg>`;
}

// ---------------- boot ----------------
(async function boot() {
  health(); setInterval(health, 15000);
  try { await loadRepos(); } catch (err) { $("#repo-list").innerHTML = `<p class="error">${esc(err.message)}</p>`; }
  const tab = location.hash.slice(1);
  if (["ask", "repos", "eval"].includes(tab)) showTab(tab);
  if (!state.repos.length) showTab("repos");
})();

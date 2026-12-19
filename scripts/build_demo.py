import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORTS = REPO_ROOT / "reports"
DEFAULT_OUT = REPO_ROOT / "docs" / "demo.html"

RUNS: tuple[tuple[str, str, str], ...] = (
    ("baseline_metrics", "baseline", "rerank on, abstention floor 0.0"),
    ("iteration2_metrics", "iteration 2", "abstention floor 0.56"),
    ("rerank_off_metrics", "rerank off", "ablation without reranking"),
)

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
STAGES = ("dense", "sparse", "fused", "reranked")
TOP_RESULTS = 2


def _trim_stage(stage: dict[str, Any]) -> dict[str, Any]:
    results = stage.get("results", [])[:TOP_RESULTS]
    return {
        "k": stage.get("k"),
        "top": [{"chunk_id": str(item.get("chunk_id"))} for item in results],
    }


def _compact_query(entry: dict[str, Any]) -> dict[str, Any]:
    diagnose = entry.get("diagnose") or {}
    evidence = diagnose.get("evidence") or {}
    stages = diagnose.get("stages") or {}
    return {
        "qid": entry.get("qid"),
        "type": entry.get("query_type"),
        "question": entry.get("question"),
        "answer": entry.get("answer"),
        "reference": entry.get("reference_answer"),
        "abstained": bool(entry.get("abstained")),
        "metrics": entry.get("metrics") or {},
        "stages": {name: _trim_stage(stages.get(name) or {}) for name in STAGES},
        "hit": evidence.get("stage_hit") or {},
        "rank": evidence.get("stage_rank") or {},
        "reason": evidence.get("failure_reason"),
        "first_failure": evidence.get("first_failure_stage"),
        "expected": evidence.get("expected_chunk_ids") or [],
        "retrieved": entry.get("retrieved_chunk_ids") or [],
        "latency_ms": entry.get("latency_ms") or {},
        "cost_usd": entry.get("cost_usd") or {},
        "token_usage": entry.get("token_usage") or {},
    }


def load_run(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "run_id": payload.get("run_id"),
        "config": payload.get("config") or {},
        "overall": payload.get("overall") or {},
        "by_query_type": payload.get("by_query_type") or {},
        "queries": [_compact_query(entry) for entry in payload.get("per_query") or []],
    }


def build(reports_dir: Path, out_path: Path) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for stem, label, blurb in RUNS:
        path = reports_dir / f"{stem}.json"
        if not path.exists():
            print(f"  skipping {label}: {path.name} not found")
            continue
        run = load_run(path)
        run["key"] = stem
        run["label"] = label
        run["blurb"] = blurb
        runs.append(run)
    if not runs:
        raise SystemExit(f"no run files found in {reports_dir}")

    data = {"runs": runs, "metrics": list(METRICS)}
    html = TEMPLATE.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    return {
        "runs": [r["label"] for r in runs],
        "queries": sum(len(r["queries"]) for r in runs),
        "bytes": len(html.encode("utf-8")),
    }


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Failure analysis explorer</title>
<style>
  :root {
    --bg: #0e1116;
    --surface: #151a21;
    --surface-2: #1b212b;
    --ink: #e6ebf2;
    --body: #adb6c4;
    --muted: #7c8698;
    --accent: #6ea8fe;
    --ok: #5a9e72;
    --bad: #bd5f64;
    --warn: #ab8845;
    --gap: 20px;
    --radius: 3px;
    --shadow: 0 1px 2px rgba(3, 6, 11, 0.55), 0 12px 30px rgba(3, 6, 11, 0.28);
    --shadow-soft: 0 1px 1px rgba(3, 6, 11, 0.45), 0 4px 12px rgba(3, 6, 11, 0.2);
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; background: var(--bg); color: var(--body);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 14px; line-height: 1.6; font-weight: 400; text-align: left;
    -webkit-font-smoothing: antialiased;
  }
  .page { max-width: 1180px; margin: 0 auto; padding: 56px 40px 72px; }
  h1, h2, h3, p, ul, table { margin: 0; }
  h1 {
    font-size: 34px; line-height: 1.15; font-weight: 600; color: var(--ink);
    letter-spacing: normal;
  }
  h2 { font-size: 19px; line-height: 1.4; font-weight: 600; color: var(--ink); }
  h3 {
    font-size: 14px; line-height: 1.4; font-weight: 600; color: var(--ink);
    margin: 40px 0 14px;
  }
  .lede { color: var(--body); max-width: 62ch; margin-top: 12px; }
  .lede a { color: var(--accent); text-decoration: none; }
  .lede a:hover { text-decoration: underline; }
  .num { font-variant-numeric: tabular-nums; }

  header.top { display: flex; flex-wrap: wrap; gap: var(--gap); align-items: flex-end; }
  .top .title { flex: 1; min-width: 320px; }
  .switcher { display: flex; flex-direction: column; gap: 8px; align-items: flex-start; }
  .switcher > .label { color: var(--muted); font-size: 12px; }
  .switcher .opts { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    font: inherit; font-weight: 400; color: var(--body); background: var(--surface);
    border: 0; border-radius: var(--radius); padding: 9px 20px; cursor: pointer;
    box-shadow: var(--shadow-soft); transition: color 120ms, background 120ms;
  }
  button:hover { color: var(--ink); background: var(--surface-2); }
  button[aria-pressed="true"] {
    background: var(--accent); color: #0b1220; font-weight: 500;
  }
  button:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }

  .stats {
    display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: var(--gap); margin-top: 40px;
  }
  .stat {
    background: var(--surface); border-radius: var(--radius); padding: 16px 18px;
    box-shadow: var(--shadow-soft);
  }
  .stat .label { color: var(--muted); font-size: 12px; }
  .stat .value {
    font-size: 24px; line-height: 1.2; font-weight: 600; color: var(--ink);
    text-align: right; margin-top: 6px;
  }
  .stat.flag .value { color: var(--bad); }
  .stat .note { color: var(--muted); font-size: 12px; text-align: right; margin-top: 2px; }

  .layout { display: grid; grid-template-columns: 330px minmax(0, 1fr); gap: var(--gap); margin-top: 40px; }
  @media (max-width: 940px) {
    .layout { grid-template-columns: 1fr; }
    .stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .page { padding: 40px 22px 56px; }
  }

  .panel {
    background: var(--surface); border-radius: var(--radius); box-shadow: var(--shadow);
  }
  .controls { padding: 18px; display: flex; flex-direction: column; gap: 16px; }
  .field { display: flex; flex-direction: column; gap: 6px; }
  .field label { color: var(--muted); font-size: 12px; }
  input[type="search"] {
    font: inherit; color: var(--ink); background: var(--surface-2);
    border: 0; border-radius: var(--radius); padding: 9px 12px; width: 100%;
  }
  input[type="search"]:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
  .seg { display: flex; flex-wrap: wrap; gap: 6px; }
  .seg button { padding: 6px 12px; font-size: 12.5px; box-shadow: none; background: var(--surface-2); }
  .seg button[aria-pressed="true"] { background: var(--accent); color: #0b1220; }

  .rows { max-height: 560px; overflow-y: auto; padding: 6px 0 10px; }
  .row {
    display: grid; grid-template-columns: 46px 1fr; gap: 10px; align-items: baseline;
    width: 100%; text-align: left; background: transparent; border: 0; border-radius: 0;
    padding: 9px 18px; box-shadow: none; color: var(--body);
  }
  .row:hover { background: var(--surface-2); }
  .row[aria-selected="true"] { background: var(--surface-2); box-shadow: inset 2px 0 0 var(--accent); }
  .row .qid { color: var(--muted); font-size: 12px; }
  .row .text { font-size: 13px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .row .mark { color: var(--muted); }

  .empty { padding: 28px 18px; display: flex; flex-direction: column; gap: 14px; align-items: flex-start; }
  .empty p { color: var(--muted); }
  .empty button { background: var(--accent); color: #0b1220; font-weight: 500; }

  .detail { padding: 26px 28px 30px; }
  .meta { color: var(--muted); font-size: 12.5px; margin-top: 10px; }
  .meta span + span::before { content: "\00B7"; margin: 0 8px; color: var(--muted); }
  .meta .answered { color: var(--muted); }
  .meta .refused { color: var(--warn); }

  .funnel { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--gap); }
  @media (max-width: 720px) { .funnel { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .stage { background: var(--surface-2); border-radius: var(--radius); padding: 14px 15px; }
  .stage .name { color: var(--muted); font-size: 12px; }
  .stage .state { color: var(--ink); font-size: 15px; font-weight: 500; margin-top: 6px; }
  .stage.found .state { color: var(--ok); }
  .stage.missed .state { color: var(--bad); }
  .stage .where { color: var(--muted); font-size: 12px; margin-top: 6px; overflow-wrap: anywhere; }
  .stage .flag { color: var(--bad); font-size: 12px; margin-top: 8px; }

  .diagnosis { margin-top: var(--gap); color: var(--body); }
  .diagnosis strong { color: var(--ink); font-weight: 600; }
  .caveat {
    margin-top: 14px; padding: 14px 16px; background: var(--surface-2);
    border-radius: var(--radius); color: var(--body); font-size: 13px;
  }
  .caveat strong { color: var(--ink); font-weight: 600; }

  .meters { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--gap); }
  @media (max-width: 720px) { .meters { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  .meter { background: var(--surface-2); border-radius: var(--radius); padding: 13px 15px; }
  .meter .label { color: var(--muted); font-size: 12px; }
  .meter .value { color: var(--ink); font-size: 15px; font-weight: 500; text-align: right; margin-top: 4px; }
  .track { height: 3px; background: #232a35; border-radius: 2px; margin-top: 10px; overflow: hidden; }
  .track span { display: block; height: 100%; background: var(--accent); }
  .track span.low { background: var(--bad); }
  .track span.mid { background: var(--warn); }
  .track span.high { background: var(--ok); }

  .pair { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: var(--gap); }
  @media (max-width: 820px) { .pair { grid-template-columns: 1fr; } }
  .box { background: var(--surface-2); border-radius: var(--radius); padding: 16px 18px; }
  .box .label { color: var(--muted); font-size: 12px; margin-bottom: 8px; }
  .box .text {
    color: var(--body); max-height: 180px; overflow-y: auto;
    white-space: pre-wrap; overflow-wrap: anywhere; text-align: left;
  }
  .box.answer .text { color: var(--ink); }

  .lines { display: flex; flex-direction: column; gap: 8px; }
  .line { display: grid; grid-template-columns: 96px 1fr; gap: 12px; align-items: baseline; font-size: 13px; }
  .line .label { color: var(--muted); font-size: 12px; }
  .line .value { color: var(--body); overflow-wrap: anywhere; text-align: left; }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 12px 14px; text-align: left; color: var(--body); }
  th { color: var(--muted); font-size: 12px; font-weight: 400; }
  td.n, th.n { text-align: right; }

  footer { margin-top: 48px; color: var(--muted); font-size: 12px; line-height: 1.7; }
  footer .runline { margin-top: 10px; }
  footer a { color: var(--accent); text-decoration: none; }
  footer a:hover { text-decoration: underline; }
</style>
</head>
<body>
<div class="page">
  <header class="top">
    <div class="title">
      <h1>Failure analysis explorer</h1>
      <p class="lede">Pick a question to see which retrieval stage lost the evidence. Every figure
        is read from the committed evaluation reports.</p>
    </div>
    <div class="switcher">
      <span class="label" id="run-label">Run</span>
      <div class="opts" id="runs" role="group" aria-labelledby="run-label"></div>
    </div>
  </header>

  <div class="stats" id="stats"></div>

  <div class="layout">
    <div class="panel">
      <div class="controls">
        <div class="field">
          <label for="search">Search questions</label>
          <input id="search" type="search" autocomplete="off">
        </div>
        <div class="field">
          <span class="label" id="type-label" style="color:var(--muted);font-size:12px">Question type</span>
          <div class="seg" id="types" role="group" aria-labelledby="type-label"></div>
        </div>
      </div>
      <div class="rows" id="rows" role="listbox" aria-label="Questions"></div>
    </div>
    <div class="panel" id="detail"></div>
  </div>

  <footer>
    <div id="typesummary"></div>
    <div class="runline" id="runline"></div>
    <div class="runline"><a href="https://github.com/sabir-abdalla/rag-eval-lab">Source on GitHub</a></div>
  </footer>
</div>

<script>
const DATA = __DATA__;
let runIdx = 0, typeFilter = "all", query = "", selected = 0, wantedQid = null;

const STAGE_LABELS = {
  dense: "Dense search",
  sparse: "Keyword search",
  fused: "Rank fusion",
  reranked: "Reranker",
};

function initFromUrl() {
  const params = new URLSearchParams(location.search);
  const run = params.get("run");
  if (run !== null) {
    const norm = (text) => text.toLowerCase().replace(/[\s_-]/g, "");
    const byName = DATA.runs.findIndex((r) => norm(r.key) === norm(run) || norm(r.label) === norm(run));
    const byIndex = Number.parseInt(run, 10);
    runIdx = byName >= 0 ? byName : (Number.isInteger(byIndex) && byIndex < DATA.runs.length ? byIndex : 0);
  }
  wantedQid = params.get("q");
}

const el = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const pct = (v) => (v === null || v === undefined) ? "not measured" : (v * 100).toFixed(1) + "%";
const fix = (v, d) => (v === null || v === undefined) ? "not measured" : Number(v).toFixed(d);
const level = (v) => (v === null || v === undefined) ? "low" : v >= 0.8 ? "high" : v >= 0.5 ? "mid" : "low";
const run = () => DATA.runs[runIdx];

function shortChunk(id) {
  if (!id) return "";
  const parts = String(id).split("/");
  const doc = (parts[1] || parts[0] || "").replace("doc_", "");
  const ord = parts.length > 2 ? " chunk " + Number(parts[2]) : "";
  return doc + ord;
}

function failedStages(q) {
  switch (q.first_failure) {
    case "dense": return ["dense"];
    case "sparse": return ["sparse"];
    case "dense+sparse": return ["dense", "sparse"];
    case "fusion": return ["fused"];
    case "rerank": return ["reranked"];
    default: return [];
  }
}

function label(text) {
  return text.charAt(0).toUpperCase() + text.slice(1).replace(/_/g, " ");
}

const REASONS = {
  success: "the evidence survived every stage",
  reranker_filtered: "rank fusion kept it, the reranker cut it",
  retrieval_miss: "neither first-stage retriever found it",
  dense_miss: "dense search missed it, keyword search found it",
  sparse_miss: "keyword search missed it, dense search found it",
  fusion_lost: "both retrievers found it and rank fusion dropped it",
  not_applicable: "unanswerable question, so there was nothing to retrieve",
  no_evidence_defined: "no expected evidence was resolved",
};

function filtered() {
  const needle = query.trim().toLowerCase();
  return run().queries.filter((q) => {
    if (typeFilter !== "all" && q.type !== typeFilter) return false;
    if (!needle) return true;
    return q.question.toLowerCase().includes(needle) || q.qid.toLowerCase().includes(needle);
  });
}

function renderRuns() {
  el("runs").innerHTML = DATA.runs.map((r, i) =>
    `<button data-run="${i}" aria-pressed="${i === runIdx}" title="${esc(r.blurb)}">Show ${esc(r.label)}</button>`
  ).join("");
  el("runs").querySelectorAll("button").forEach((b) => b.onclick = () => {
    runIdx = +b.dataset.run; selected = 0; renderAll();
  });
}

function renderStats() {
  const o = run().overall;
  const items = [
    ["Faithfulness", fix(o.faithfulness, 4), `${o.n_questions} questions`, false],
    ["Answer relevancy", fix(o.answer_relevancy, 4), "", false],
    ["Context precision", fix(o.context_precision, 4), "", false],
    ["Context recall", fix(o.context_recall, 4), "", false],
    ["Abstention accuracy", fix(o.abstention_accuracy, 4), "8 unanswerable", (o.abstention_accuracy ?? 0) < 0.6],
  ];
  el("stats").innerHTML = items.map(([label, value, note, flag]) =>
    `<div class="stat ${flag ? "flag" : ""}">
       <div class="label">${label}</div>
       <div class="value num">${value}</div>
       <div class="note">${esc(note)}</div>
     </div>`).join("");
}

function renderTypes() {
  const counts = {};
  run().queries.forEach((q) => counts[q.type] = (counts[q.type] || 0) + 1);
  const options = [["all", "All", run().queries.length],
    ...Object.entries(counts).map(([t, n]) => [t, t.replace("_", " "), n])];
  el("types").innerHTML = options.map(([key, label, n]) =>
    `<button data-type="${key}" aria-pressed="${key === typeFilter}">${esc(label)} (${n})</button>`).join("");
  el("types").querySelectorAll("button").forEach((b) => b.onclick = () => {
    typeFilter = b.dataset.type; selected = 0; renderTypes(); renderRows(); renderDetail();
  });
}

function renderRows() {
  const list = filtered();
  if (!list.length) {
    el("rows").innerHTML = `<div class="empty">
      <p>No questions match this filter.</p>
      <button id="clear">Clear filters</button></div>`;
    el("clear").onclick = () => {
      query = ""; el("search").value = ""; typeFilter = "all";
      renderTypes(); renderRows(); renderDetail();
    };
    return;
  }
  if (selected >= list.length) selected = 0;
  el("rows").innerHTML = list.map((q, i) =>
    `<button class="row" role="option" aria-selected="${i === selected}" data-i="${i}">
       <span class="qid num">${esc(q.qid)}</span>
       <span class="text">${esc(q.question)}</span>
     </button>`).join("");
  el("rows").querySelectorAll(".row").forEach((b) => b.onclick = () => {
    selected = +b.dataset.i; renderRows(); renderDetail();
  });
}

function renderDetail() {
  const list = filtered();
  const q = list[selected];
  if (!q) { el("detail").innerHTML = `<div class="empty"><p>No question selected.</p></div>`; return; }

  const rerankOn = (run().config || {}).rerank_enabled !== false;
  const stageLabel = { ...STAGE_LABELS, reranked: rerankOn ? "Reranker" : "Top 3 cut" };
  const failed = new Set(failedStages(q));
  const funnel = ["dense", "sparse", "fused", "reranked"].map((name) => {
    const found = !!q.hit[name];
    const stage = q.stages[name] || {};
    const top = (stage.top || [])[0];
    const where = found ? "at rank " + q.rank[name] : (top ? "best match " + shortChunk(top.chunk_id) : "no results");
    return `<div class="stage ${found ? "found" : "missed"}">
      <div class="name">${stageLabel[name]}</div>
      <div class="state">${found ? "Found" : "Missed"}</div>
      <div class="where">${esc(where)}</div>
      ${failed.has(name) ? '<div class="flag">failure starts here</div>' : ""}
    </div>`;
  }).join("");

  const meters = DATA.metrics.map((m) => {
    const v = q.metrics[m];
    const width = (v === null || v === undefined) ? 0 : Math.max(0, Math.min(1, v)) * 100;
    return `<div class="meter">
      <div class="label">${label(m)}</div>
      <div class="value num">${fix(v, 4)}</div>
      <div class="track"><span class="${level(v)}" style="width:${width.toFixed(1)}%"></span></div>
    </div>`;
  }).join("");

  const lat = q.latency_ms || {}, cost = q.cost_usd || {}, tok = q.token_usage || {};
  const lines = [
    ["Expected", q.expected.length ? q.expected.map(shortChunk).join(", ") : "none recorded"],
    ["Retrieved", q.retrieved.length ? q.retrieved.slice(0, 4).map(shortChunk).join(", ") : "nothing"],
    ["Latency", fix(lat.total, 2) + " ms"],
    ["Cost", "$" + fix(cost.total, 6)],
    ["Tokens", `${tok.input_tokens ?? 0} in, ${tok.output_tokens ?? 0} out`],
  ];

  const reasonText = (q.reason === "reranker_filtered" && !rerankOn)
    ? "rank fusion kept it, the top 3 cut dropped it"
    : (REASONS[q.reason] || "");

  el("detail").innerHTML = `<div class="detail">
    <h2>${esc(q.question)}</h2>
    <div class="meta">
      <span>${esc(label(q.type))}</span>
      <span class="${q.abstained ? "refused" : "answered"}">${q.abstained ? "refused to answer" : "answered"}</span>
      <span class="num">${esc(q.qid)}</span>
    </div>

    <h3>Stage funnel</h3>
    <div class="funnel">${funnel}</div>

    <p class="diagnosis"><strong>Diagnosis:</strong> ${esc(label(q.reason || ""))}
      &mdash; ${esc(reasonText)}.</p>
    ${caveat(q)}

    <h3>Metrics for this question</h3>
    <div class="meters">${meters}</div>

    <h3>Answer and reference</h3>
    <div class="pair">
      <div class="box answer">
        <div class="label">${q.abstained ? "Generated (refusal)" : "Generated (extractive)"}</div>
        <div class="text">${esc(q.answer)}</div>
      </div>
      <div class="box">
        <div class="label">Reference</div>
        <div class="text">${esc(q.reference)}</div>
      </div>
    </div>

    <h3>Evidence and run details</h3>
    <div class="lines">
      ${lines.map(([label, value]) => `<div class="line">
        <div class="label">${label}</div><div class="value">${esc(value)}</div></div>`).join("")}
    </div>
  </div>`;
}

function caveat(q) {
  if (!q.expected.length || q.reason === "success" || q.reason === "not_applicable") return "";
  const support = Math.max(q.metrics.context_recall ?? 0, q.metrics.context_precision ?? 0);
  if (support < 0.5) return "";
  return `<div class="caveat"><strong>Chunk-level miss, fact-level hit.</strong>
    The expected chunk appeared in no stage, yet the retrieved context still supports
    ${pct(q.metrics.context_recall)} of the reference answer. The same fact is stated on other
    pages, so matching on expected chunk IDs and matching on answer support disagree here.
    Both are reported for that reason.</div>`;
}

function renderFooter() {
  el("typesummary").innerHTML = `<table>
    <thead><tr><th>Question type</th><th class="n">Questions</th><th class="n">Faithfulness</th>
      <th class="n">Answer relevancy</th><th class="n">Context precision</th><th class="n">Context recall</th></tr></thead>
    <tbody>${Object.entries(run().by_query_type).map(([type, v]) => `<tr>
      <td>${esc(label(type))}</td>
      <td class="n num">${v.n_questions}</td>
      <td class="n num">${fix(v.faithfulness, 4)}</td>
      <td class="n num">${fix(v.answer_relevancy, 4)}</td>
      <td class="n num">${fix(v.context_precision, 4)}</td>
      <td class="n num">${fix(v.context_recall, 4)}</td></tr>`).join("")}</tbody>
  </table>`;
  const c = run().config || {};
  el("runline").textContent =
    `Run ${run().run_id}, seed ${c.seed}, ${c.chunking_strategy} chunking, ` +
    `reranking ${c.rerank_enabled ? "on" : "off"}, abstention floor ${c.abstention_score_floor}. ` +
    `Static page generated by python -m scripts.build_demo. The reader is extractive, so ` +
    `faithfulness is 1.0 by construction and every difference above is a retrieval effect.`;
}

function renderAll() {
  if (wantedQid) {
    const index = filtered().findIndex((item) => item.qid === wantedQid);
    if (index >= 0) selected = index;
    wantedQid = null;
  }
  renderRuns(); renderStats(); renderTypes(); renderRows(); renderDetail(); renderFooter();
}

el("search").addEventListener("input", (e) => {
  query = e.target.value; selected = 0; renderRows(); renderDetail();
});

document.addEventListener("keydown", (e) => {
  if (e.target === el("search")) return;
  if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
  const list = filtered();
  if (!list.length) return;
  selected = (selected + (e.key === "ArrowDown" ? 1 : -1) + list.length) % list.length;
  renderRows(); renderDetail(); e.preventDefault();
});

initFromUrl();
renderAll();
</script>
</body>
</html>
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the static failure analysis explorer.")
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    stats = build(args.reports, args.out)
    print(
        f"wrote {args.out} ({stats['bytes'] / 1024:.0f} KiB), "
        f"{len(stats['runs'])} runs, {stats['queries']} query views"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

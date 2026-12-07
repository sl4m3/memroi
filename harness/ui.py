"""Local Browser Workstation (UI) for configuring, running, and analyzing MemROI.

Zero external dependencies: pure Python 3.10+ stdlib ``ThreadingHTTPServer``
bound strictly to loopback by default, serving a self-contained HTML+CSS+JS
scientific console with visual Experiment Builder, live run runner, bundle
verification, and 5 interactive SVG charts.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, urlsplit

from .bundle_verify import discover_bundles
from .compare import (
    compare_bundles,
    render_accuracy_vs_cost_svg,
    render_cost_breakdown_svg,
    render_error_taxonomy_svg,
    render_latency_profile_svg,
    render_markdown,
    render_token_breakdown_svg,
    write_comparison_report,
)
from .spec import experiment_spec_from_dict
from .station import run_experiment

ROOT = Path(__file__).resolve().parents[1]

_ENV_STATUS_KEYS: tuple[str, ...] = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "MEMROI_INFERENCE_TOKEN",
    "MEMROI_MEM0_API_KEY",
    "MEMROI_ZEP_API_KEY",
    "MEMROI_SUPERMEMORY_API_KEY",
    "MEMROI_SUPERMEMORY_LOCAL_API_KEY",
    "MEMROI_LEDGERMIND_API_TOKEN",
)

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_filename(raw: str, default: str = "experiment") -> str:
    trimmed = raw.strip()
    if "/" in trimmed or "\\" in trimmed or ".." in trimmed:
        raise ValueError("filename must not contain path separators or '..'")
    stem = _SAFE_NAME_RE.sub("-", trimmed).strip(".-")
    if not stem:
        stem = default
    if not stem.endswith(".json"):
        stem = f"{stem}.json"
    return stem


def _env_presence() -> dict[str, bool]:
    return {key: bool(os.environ.get(key, "").strip()) for key in _ENV_STATUS_KEYS}


def _render_svgs_map(comparison: dict[str, Any]) -> dict[str, str]:
    return {
        "accuracy_vs_cost": render_accuracy_vs_cost_svg(comparison),
        "cost_breakdown": render_cost_breakdown_svg(comparison),
        "token_breakdown": render_token_breakdown_svg(comparison),
        "latency_profile": render_latency_profile_svg(comparison),
        "error_taxonomy": render_error_taxonomy_svg(comparison),
    }


_HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MemROI Scientific Station</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-2: #1f2937;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #3b82f6;
    --accent-2: #10b981;
    --warn: #f59e0b;
    --err: #ef4444;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 14px 24px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .brand { font-size: 18px; font-weight: 700; letter-spacing: -0.02em; }
  .brand span { color: var(--accent); }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; }
  .tab-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid var(--border);
    padding: 7px 14px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
  }
  .tab-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  main { max-width: 1360px; margin: 0 auto; padding: 20px 24px 48px; }
  .hidden { display: none !important; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px;
    margin-bottom: 16px;
  }
  .card h2 {
    margin: 0 0 12px;
    font-size: 15px;
    font-weight: 600;
    color: #e2e8f0;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .fields { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
  input, select, textarea {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 9px;
    font-size: 13px;
    font-family: inherit;
  }
  textarea.code {
    width: 100%;
    min-height: 260px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12px;
  }
  .row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  button.primary {
    background: var(--accent);
    color: #fff;
    border: none;
    padding: 8px 14px;
    border-radius: 6px;
    font-weight: 600;
    cursor: pointer;
    font-size: 13px;
  }
  button.success {
    background: var(--accent-2);
    color: #fff;
    border: none;
    padding: 8px 14px;
    border-radius: 6px;
    font-weight: 600;
    cursor: pointer;
    font-size: 13px;
  }
  button.secondary {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    padding: 7px 12px;
    border-radius: 6px;
    font-weight: 500;
    cursor: pointer;
    font-size: 12px;
  }
  button.danger {
    background: rgba(239, 68, 68, 0.15);
    color: #fca5a5;
    border: 1px solid rgba(239, 68, 68, 0.4);
    padding: 5px 9px;
    border-radius: 6px;
    cursor: pointer;
    font-size: 12px;
  }
  .pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--panel-2);
  }
  .pill.ok { background: rgba(16, 185, 129, 0.15); color: #6ee7b7; border-color: rgba(16, 185, 129, 0.4); }
  .pill.fail { background: rgba(239, 68, 68, 0.15); color: #fca5a5; border-color: rgba(239, 68, 68, 0.4); }
  .pill.warn { background: rgba(245, 158, 11, 0.15); color: #fcd34d; border-color: rgba(245, 158, 11, 0.4); }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; }
  .svg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; }
  .svg-frame { background: #fff; border-radius: 8px; padding: 8px; overflow-x: auto; }
  .status-banner {
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 12px;
    font-size: 13px;
    border: 1px solid var(--border);
    background: var(--panel-2);
  }
  .check-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 8px; }
  .check-item { padding: 8px 10px; border: 1px solid var(--border); border-radius: 6px; font-size: 12px; }
</style>
</head>
<body>
<header>
  <div class="brand">Mem<span>ROI</span> Scientific Station <span style="font-size:12px;color:#94a3b8;font-weight:500;">memroi-0.3</span></div>
  <div class="tabs">
    <button class="tab-btn active" data-tab="builder">1. Experiment Builder</button>
    <button class="tab-btn" data-tab="results">2. Results &amp; Charts</button>
    <button class="tab-btn" data-tab="verifier">3. Bundle Verifier</button>
  </div>
</header>
<main>
  <!-- TAB 1: EXPERIMENT BUILDER -->
  <section id="tab-builder">
    <div class="card">
      <h2>
        <span>Preset &amp; Actions</span>
        <div id="env-pills" class="row"></div>
      </h2>
      <div class="row">
        <select id="preset-select" style="min-width:260px;"></select>
        <button id="btn-load-preset" class="secondary">Load Preset</button>
        <button id="btn-validate" class="secondary">Validate Spec</button>
        <button id="btn-save-spec" class="secondary">Save Spec JSON</button>
        <button id="btn-run" class="success">Run Experiment</button>
      </div>
      <div id="builder-status" class="status-banner hidden" style="margin-top:12px;"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>General &amp; Execution Policy</h2>
        <div class="fields">
          <label>Experiment Name <input id="f-name" type="text"/></label>
          <label>Suite
            <select id="f-suite"><option value="mini">mini (6 rounds / 3 probes)</option><option value="real">real (323 rounds / 24 probes)</option></select>
          </label>
          <label>Agent Mode
            <select id="f-agent-mode"><option value="action_loop">action_loop</option><option value="single_shot">single_shot</option></select>
          </label>
          <label>Ingest Granularity
            <select id="f-granularity"><option value="round">round</option><option value="event">event</option></select>
          </label>
          <label>Top-K <input id="f-top-k" type="number" min="0"/></label>
          <label>Injection Token Cap <input id="f-cap" type="number" min="1"/></label>
          <label>Max Action Steps <input id="f-steps" type="number" min="1"/></label>
          <label>Max Repairs <input id="f-repairs" type="number" min="0"/></label>
          <label>Repeats <input id="f-repeats" type="number" min="1"/></label>
          <label>Budget Cap USD <input id="f-budget" type="text"/></label>
        </div>
      </div>

      <div class="card">
        <h2>Agent LLM Profile (Evaluated Agent)</h2>
        <div class="fields">
          <label>Provider
            <select id="a-provider"><option value="openai_compatible">openai_compatible</option><option value="mock">mock (self-test)</option></select>
          </label>
          <label>Base URL <input id="a-base-url" type="text"/></label>
          <label>Model <input id="a-model" type="text"/></label>
          <label>API Key Env <input id="a-key-env" type="text"/></label>
          <label>Route <input id="a-route" type="text" placeholder="optional"/></label>
          <label>Reasoning Effort
            <select id="a-effort"><option value="">(unset for mock)</option><option value="none">none</option><option value="minimal">minimal</option><option value="low">low</option><option value="medium">medium</option><option value="high">high</option></select>
          </label>
          <label>Max Tokens <input id="a-max-tokens" type="number" min="1"/></label>
          <label>Input $/1M <input id="a-pin" type="text"/></label>
          <label>Cached $/1M <input id="a-pcache" type="text"/></label>
          <label>Output $/1M <input id="a-pout" type="text"/></label>
          <label>Reasoning $/1M <input id="a-preason" type="text"/></label>
        </div>
      </div>

      <div class="card">
        <h2>
          <span>Memory LLM Profile (Ingestion / Extraction)</span>
          <button id="btn-copy-llm" class="secondary">Copy Agent -&gt; Memory</button>
        </h2>
        <div class="fields">
          <label>Provider
            <select id="m-provider"><option value="openai_compatible">openai_compatible</option><option value="mock">mock (self-test)</option></select>
          </label>
          <label>Base URL <input id="m-base-url" type="text"/></label>
          <label>Model <input id="m-model" type="text"/></label>
          <label>API Key Env <input id="m-key-env" type="text"/></label>
          <label>Route <input id="m-route" type="text" placeholder="optional"/></label>
          <label>Reasoning Effort
            <select id="m-effort"><option value="">(unset for mock)</option><option value="none">none</option><option value="minimal">minimal</option><option value="low">low</option><option value="medium">medium</option><option value="high">high</option></select>
          </label>
          <label>Max Tokens <input id="m-max-tokens" type="number" min="1"/></label>
          <label>Input $/1M <input id="m-pin" type="text"/></label>
          <label>Cached $/1M <input id="m-pcache" type="text"/></label>
          <label>Output $/1M <input id="m-pout" type="text"/></label>
          <label>Reasoning $/1M <input id="m-preason" type="text"/></label>
        </div>
      </div>

      <div class="card">
        <h2>Embedding Profile</h2>
        <div class="fields">
          <label>Provider <input id="e-provider" type="text"/></label>
          <label>Base URL <input id="e-base-url" type="text"/></label>
          <label>Model <input id="e-model" type="text"/></label>
          <label>API Key Env <input id="e-key-env" type="text"/></label>
          <label>Dimensions <input id="e-dims" type="number" min="1"/></label>
          <label>Embedding $/1M <input id="e-pemb" type="text"/></label>
          <label style="flex-direction:row;align-items:center;gap:6px;padding-top:18px;">
            <input id="e-builtin" type="checkbox"/> Built-in Local
          </label>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Memory Systems (Arms Matrix)</span>
        <button id="btn-add-arm" class="secondary">+ Add Arm</button>
      </h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Adapter</th><th>Mode</th><th>Base URL</th><th>API Key Env</th><th>Proxy</th><th>Proxy Port</th><th>Notes</th><th></th>
            </tr>
          </thead>
          <tbody id="arms-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Raw ExperimentSpec JSON</span>
        <div class="row">
          <button id="btn-apply-json" class="secondary">Apply JSON to Form</button>
        </div>
      </h2>
      <textarea id="raw-json" class="code"></textarea>
    </div>

    <div id="runs-card" class="card hidden">
      <h2>Background Runs</h2>
      <div id="runs-list"></div>
    </div>
  </section>

  <!-- TAB 2: RESULTS & CHARTS -->
  <section id="tab-results" class="hidden">
    <div class="card">
      <h2>
        <span>Compare Experiment Bundles</span>
        <span id="parity-badge" class="pill">-</span>
      </h2>
      <div class="row">
        <label style="flex:1;min-width:280px;">
          Bundle Directories (comma-separated)
          <input id="compare-dirs" type="text"/>
        </label>
        <button id="btn-refresh-compare" class="primary" style="margin-top:16px;">Load &amp; Compare</button>
        <button id="btn-export-report" class="success" style="margin-top:16px;">Export MD + 5 SVGs</button>
      </div>
      <div id="compare-status" class="status-banner hidden" style="margin-top:12px;"></div>
    </div>

    <div class="card">
      <h2>Leaderboard</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Adapter</th><th>Probes</th><th>Fields</th><th>Model Total</th><th>Actual</th><th>Billed Delta</th><th>Agent Tok</th><th>Memory LLM Tok</th><th>Retrieve p50</th><th>Scope</th><th>Verified</th>
            </tr>
          </thead>
          <tbody id="leaderboard-tbody"></tbody>
        </table>
      </div>
    </div>

    <div id="charts-grid" class="svg-grid"></div>
  </section>

  <!-- TAB 3: BUNDLE VERIFIER -->
  <section id="tab-verifier" class="hidden">
    <div class="card">
      <h2>Independent Scientific Verification (memroi verify-bundle)</h2>
      <p style="font-size:13px;color:var(--muted);margin-top:0;">
        Recomputes probe accuracy, error taxonomy, and agent token usage directly from <code>probes.jsonl</code>, validates <code>spec_sha256</code> / <code>corpus_sha256</code> / <code>rubric_sha256</code>, verifies metering boundaries, and checks every artifact for leaked secrets.
      </p>
      <div id="verifier-list"></div>
    </div>
  </section>
</main>

<script>
const ADAPTERS = ["no_memory","raw_history","sqlite_fts5","mem0","ledgermind","cognee","hindsight","reme","supermemory_local","claude_mem","zep","http_generic"];
let presets = [];
let currentSpec = null;
let pollTimer = null;

function el(tag, attrs = {}, text = null) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "className") node.className = v;
    else node.setAttribute(k, v);
  }
  if (text !== null) node.textContent = text;
  return node;
}

function showStatus(id, msg, kind = "") {
  const box = document.getElementById(id);
  box.textContent = msg;
  box.className = "status-banner" + (kind ? " " + kind : "");
  box.classList.remove("hidden");
}

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.tab;
    ["builder","results","verifier"].forEach(t => {
      document.getElementById("tab-" + t).classList.toggle("hidden", t !== target);
    });
    if (target === "results" || target === "verifier") {
      loadComparison();
    }
  });
});

function populateForm(spec) {
  currentSpec = JSON.parse(JSON.stringify(spec));
  document.getElementById("f-name").value = spec.name || "experiment";
  document.getElementById("f-suite").value = spec.suite || "mini";
  const ex = spec.execution || {};
  document.getElementById("f-agent-mode").value = ex.agent_mode || "action_loop";
  document.getElementById("f-granularity").value = ex.ingest_granularity || "round";
  document.getElementById("f-top-k").value = ex.top_k ?? 8;
  document.getElementById("f-cap").value = ex.injection_token_cap ?? 4096;
  document.getElementById("f-steps").value = ex.max_action_steps ?? 16;
  document.getElementById("f-repairs").value = ex.max_protocol_repairs ?? 2;
  document.getElementById("f-repeats").value = ex.repeats ?? 1;
  document.getElementById("f-budget").value = ex.budget_cap_usd ?? "";

  const fillLlm = (p, llm) => {
    const d = llm || {};
    const pr = d.pricing || {};
    document.getElementById(p + "-provider").value = d.provider || "mock";
    document.getElementById(p + "-base-url").value = d.base_url || "";
    document.getElementById(p + "-model").value = d.model || "";
    document.getElementById(p + "-key-env").value = d.api_key_env || "";
    document.getElementById(p + "-route").value = d.route || "";
    document.getElementById(p + "-effort").value = d.reasoning_effort || "";
    document.getElementById(p + "-max-tokens").value = d.max_tokens ?? 1024;
    document.getElementById(p + "-pin").value = pr.input_per_m ?? "0.00";
    document.getElementById(p + "-pcache").value = pr.cached_input_per_m ?? "0.00";
    document.getElementById(p + "-pout").value = pr.output_per_m ?? "0.00";
    document.getElementById(p + "-preason").value = pr.reasoning_per_m ?? "0.00";
  };
  fillLlm("a", spec.agent_llm);
  fillLlm("m", spec.memory_llm);

  const em = spec.embedding || {};
  document.getElementById("e-provider").value = em.provider || "mock";
  document.getElementById("e-base-url").value = em.base_url || "";
  document.getElementById("e-model").value = em.model || "";
  document.getElementById("e-key-env").value = em.api_key_env || "";
  document.getElementById("e-dims").value = em.dimensions ?? 1536;
  document.getElementById("e-pemb").value = (em.pricing || {}).embedding_per_m ?? "0.00";
  document.getElementById("e-builtin").checked = !!em.builtin_local;

  renderArmsTable(spec.arms || []);
  syncJsonText(spec);
}

function readLlm(p) {
  const provider = document.getElementById(p + "-provider").value;
  const effort = document.getElementById(p + "-effort").value || null;
  return {
    provider,
    base_url: document.getElementById(p + "-base-url").value.trim() || null,
    model: document.getElementById(p + "-model").value.trim() || null,
    api_key_env: document.getElementById(p + "-key-env").value.trim() || null,
    route: document.getElementById(p + "-route").value.trim() || null,
    allow_fallbacks: false,
    reasoning_effort: effort,
    temperature: 0.0,
    max_tokens: parseInt(document.getElementById(p + "-max-tokens").value || "1024", 10),
    structured_output_mode: "auto",
    timeout_s: 120.0,
    pricing: {
      as_of: "2026-12-06",
      pricing_source: "ui-configured",
      input_per_m: document.getElementById(p + "-pin").value.trim() || "0.00",
      cached_input_per_m: document.getElementById(p + "-pcache").value.trim() || "0.00",
      output_per_m: document.getElementById(p + "-pout").value.trim() || "0.00",
      reasoning_per_m: document.getElementById(p + "-preason").value.trim() || "0.00",
      embedding_per_m: "0.00",
    },
  };
}

function readFormSpec() {
  const base = currentSpec ? JSON.parse(JSON.stringify(currentSpec)) : {};
  base.name = document.getElementById("f-name").value.trim() || "experiment";
  base.suite = document.getElementById("f-suite").value;
  const budgetVal = document.getElementById("f-budget").value.trim();
  base.execution = {
    agent_mode: document.getElementById("f-agent-mode").value,
    ingest_granularity: document.getElementById("f-granularity").value,
    top_k: parseInt(document.getElementById("f-top-k").value || "8", 10),
    injection_token_cap: parseInt(document.getElementById("f-cap").value || "4096", 10),
    max_attempts: 1,
    max_action_steps: parseInt(document.getElementById("f-steps").value || "16", 10),
    max_protocol_repairs: parseInt(document.getElementById("f-repairs").value || "2", 10),
    repeats: Math.max(1, parseInt(document.getElementById("f-repeats").value || "1", 10)),
    budget_cap_usd: budgetVal ? budgetVal : null,
  };
  base.agent_llm = readLlm("a");
  base.memory_llm = readLlm("m");
  base.embedding = {
    provider: document.getElementById("e-provider").value.trim() || "mock",
    base_url: document.getElementById("e-base-url").value.trim() || null,
    model: document.getElementById("e-model").value.trim() || "mock-embed",
    api_key_env: document.getElementById("e-key-env").value.trim() || null,
    dimensions: parseInt(document.getElementById("e-dims").value || "1536", 10),
    model_aliases: [],
    builtin_local: document.getElementById("e-builtin").checked,
    pricing: {
      as_of: "2026-12-06",
      pricing_source: "ui-configured",
      embedding_per_m: document.getElementById("e-pemb").value.trim() || "0.00",
    },
  };
  base.arms = readArmsTable();
  syncJsonText(base);
  return base;
}

function syncJsonText(spec) {
  document.getElementById("raw-json").value = JSON.stringify(spec, null, 2);
}

function renderArmsTable(arms) {
  const tbody = document.getElementById("arms-tbody");
  tbody.innerHTML = "";
  arms.forEach((arm, idx) => {
    const tr = document.createElement("tr");
    if (arm.adapter_options && Object.keys(arm.adapter_options).length) {
      tr.dataset.options = JSON.stringify(arm.adapter_options);
    }
    const sel = document.createElement("select");
    const adapterChoices = ADAPTERS.includes(arm.adapter) ? ADAPTERS : [...ADAPTERS, arm.adapter];
    adapterChoices.forEach(a => {
      const opt = el("option", { value: a }, a);
      if (arm.adapter === a) opt.selected = true;
      sel.appendChild(opt);
    });
    const modeSel = document.createElement("select");
    ["live","fallback","mock"].forEach(m => {
      const opt = el("option", { value: m }, m);
      if ((arm.mode || "live") === m) opt.selected = true;
      modeSel.appendChild(opt);
    });
    const urlIn = el("input", { type: "text", value: arm.base_url || "", placeholder: "http://127.0.0.1:..." });
    const keyIn = el("input", { type: "text", value: arm.api_key_env || "", placeholder: "env var" });
    const proxyChk = el("input", { type: "checkbox" });
    proxyChk.checked = !!arm.use_proxy;
    const portIn = el("input", { type: "number", value: String(arm.proxy_port ?? 0), style: "width:80px;" });
    const notesIn = el("input", { type: "text", value: arm.notes || "" });
    const rmBtn = el("button", { className: "danger" }, "Remove");
    rmBtn.addEventListener("click", () => {
      const list = readArmsTable();
      list.splice(idx, 1);
      renderArmsTable(list);
      readFormSpec();
    });

    [sel, modeSel, urlIn, keyIn, proxyChk, portIn, notesIn].forEach(ctrl => {
      ctrl.addEventListener("change", () => readFormSpec());
    });

    [sel, modeSel, urlIn, keyIn, proxyChk, portIn, notesIn, rmBtn].forEach(ctrl => {
      const td = document.createElement("td");
      td.appendChild(ctrl);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}

function readArmsTable() {
  const rows = [];
  document.querySelectorAll("#arms-tbody tr").forEach(tr => {
    const tds = tr.querySelectorAll("td");
    const row = {
      adapter: tds[0].querySelector("select").value,
      mode: tds[1].querySelector("select").value,
      base_url: tds[2].querySelector("input").value.trim() || null,
      api_key_env: tds[3].querySelector("input").value.trim() || null,
      use_proxy: tds[4].querySelector("input").checked,
      proxy_port: parseInt(tds[5].querySelector("input").value || "0", 10),
      notes: tds[6].querySelector("input").value.trim(),
    };
    if (tr.dataset.options) {
      try {
        row.adapter_options = JSON.parse(tr.dataset.options);
      } catch (_) {}
    }
    rows.push(row);
  });
  return rows;
}

document.querySelectorAll("#tab-builder input, #tab-builder select").forEach(ctrl => {
  if (ctrl.id !== "preset-select" && ctrl.id !== "compare-dirs") {
    ctrl.addEventListener("change", () => readFormSpec());
  }
});

document.getElementById("btn-add-arm").addEventListener("click", () => {
  const arms = readArmsTable();
  arms.push({ adapter: "mem0", mode: "fallback", use_proxy: false, proxy_port: 0, notes: "" });
  renderArmsTable(arms);
  readFormSpec();
});

document.getElementById("btn-copy-llm").addEventListener("click", () => {
  const agent = readLlm("a");
  ["provider","base-url","model","key-env","route","effort","max-tokens","pin","pcache","pout","preason"].forEach(k => {
    document.getElementById("m-" + k).value = document.getElementById("a-" + k).value;
  });
  readFormSpec();
});

document.getElementById("btn-apply-json").addEventListener("click", () => {
  try {
    const parsed = JSON.parse(document.getElementById("raw-json").value);
    populateForm(parsed);
    showStatus("builder-status", "Applied JSON to form.");
  } catch (e) {
    showStatus("builder-status", "Invalid JSON: " + e.message);
  }
});

document.getElementById("btn-load-preset").addEventListener("click", () => {
  const sel = document.getElementById("preset-select").value;
  const found = presets.find(p => p.id === sel);
  if (found) {
    populateForm(found.spec);
    showStatus("builder-status", "Loaded preset: " + found.label);
  }
});

async function apiJson(url, opts = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...opts,
  });
  const data = await res.json();
  return { status: res.status, data };
}

document.getElementById("btn-validate").addEventListener("click", async () => {
  try {
    const spec = JSON.parse(document.getElementById("raw-json").value);
    const { status, data } = await apiJson("/api/validate-spec", {
      method: "POST",
      body: JSON.stringify({ spec }),
    });
    if (status === 200 && data.ok) {
      showStatus("builder-status", "Valid ExperimentSpec! sha256=" + data.spec_sha256);
    } else {
      showStatus("builder-status", "Validation error: " + (data.error || "unknown"));
    }
  } catch (e) {
    showStatus("builder-status", "Error: " + e.message);
  }
});

document.getElementById("btn-save-spec").addEventListener("click", async () => {
  try {
    const spec = JSON.parse(document.getElementById("raw-json").value);
    const { status, data } = await apiJson("/api/save-spec", {
      method: "POST",
      body: JSON.stringify({ filename: spec.name || "experiment", spec }),
    });
    if (status === 200 && data.ok) {
      showStatus("builder-status", "Saved spec to " + data.path);
    } else {
      showStatus("builder-status", "Save failed: " + (data.error || "unknown"));
    }
  } catch (e) {
    showStatus("builder-status", "Error: " + e.message);
  }
});

document.getElementById("btn-run").addEventListener("click", async () => {
  try {
    const spec = JSON.parse(document.getElementById("raw-json").value);
    const { status, data } = await apiJson("/api/run", {
      method: "POST",
      body: JSON.stringify({ spec }),
    });
    if (status !== 200 || !data.run_id) {
      showStatus("builder-status", "Launch error: " + (data.error || "unknown"));
      return;
    }
    showStatus("builder-status", "Run started (" + data.run_id + "). Polling status...");
    pollRuns();
  } catch (e) {
    showStatus("builder-status", "Error: " + e.message);
  }
});

async function pollRuns() {
  const { data } = await apiJson("/api/runs");
  const runs = data.runs || [];
  const card = document.getElementById("runs-card");
  const list = document.getElementById("runs-list");
  if (!runs.length) return;
  card.classList.remove("hidden");
  list.innerHTML = "";
  let anyRunning = false;
  runs.forEach(r => {
    if (r.status === "running") anyRunning = true;
    const row = el("div", { className: "check-item row", style: "justify-content:space-between;margin-bottom:6px;" });
    const left = el("div", {}, `${r.name} (${r.run_id}) — ${r.elapsed_s}s`);
    const badgeCls = r.status === "completed" ? "ok" : (r.status === "failed" ? "fail" : "warn");
    const badge = el("span", { className: "pill " + badgeCls }, r.status);
    row.appendChild(left);
    if (r.error) row.appendChild(el("span", { style: "color:#fca5a5;font-size:12px;" }, r.error));
    row.appendChild(badge);
    list.appendChild(row);
  });
  if (anyRunning) {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(pollRuns, 1500);
  } else {
    loadComparison();
  }
}

async function loadComparison() {
  const dirs = document.getElementById("compare-dirs").value.trim();
  const q = dirs ? "?dirs=" + encodeURIComponent(dirs) : "";
  const { status, data } = await apiJson("/api/compare" + q);
  if (status !== 200 || !data.ok) {
    showStatus("compare-status", data.error || "No bundles found yet.");
    document.getElementById("leaderboard-tbody").innerHTML = "";
    document.getElementById("charts-grid").innerHTML = "";
    document.getElementById("verifier-list").innerHTML = "";
    return;
  }
  document.getElementById("compare-status").classList.add("hidden");
  const cmp = data.comparison;
  const parity = cmp.parity_check || {};
  const badge = document.getElementById("parity-badge");
  badge.textContent = parity.consistent ? "Parity: PASS" : "Parity: MISMATCH";
  badge.className = "pill " + (parity.consistent ? "ok" : "warn");

  const lb = document.getElementById("leaderboard-tbody");
  lb.innerHTML = "";
  const verList = document.getElementById("verifier-list");
  verList.innerHTML = "";

  cmp.arms.forEach(arm => {
    const tr = document.createElement("tr");
    const agTok = ((arm.tokens || {}).agent || {}).total_tokens || 0;
    const memTok = ((arm.tokens || {}).memory_llm || {}).total_tokens || 0;
    const retMs = ((arm.latency_ms || {}).retrieve_p50 || 0).toFixed(1) + " ms";
    const actual = arm.actual_provider_usd != null ? "$" + Number(arm.actual_provider_usd).toFixed(6) : "-";
    const billed = arm.billed_key_delta_usd != null ? "$" + Number(arm.billed_key_delta_usd).toFixed(6) : (arm.billing_status || "-");
    [
      arm.adapter,
      `${arm.probes_passed}/${arm.probes_total} (${arm.accuracy_pct}%)`,
      `${arm.fields_correct}/${arm.fields_total}`,
      "$" + Number(arm.model_total_usd || 0).toFixed(6),
      actual,
      billed,
      agTok.toLocaleString(),
      memTok.toLocaleString(),
      retMs,
      arm.cost_scope || "-",
    ].forEach(val => tr.appendChild(el("td", {}, val)));
    const verTd = document.createElement("td");
    verTd.appendChild(el("span", { className: "pill " + (arm.verified ? "ok" : "fail") }, arm.verified ? "PASS" : "FAIL"));
    tr.appendChild(verTd);
    lb.appendChild(tr);

    // Populate Bundle Verifier tab
    if (arm.verification) {
      const card = el("div", { className: "card" });
      const h2 = el("h2");
      h2.appendChild(el("span", {}, `${arm.adapter} — ${arm.bundle_dir}`));
      h2.appendChild(el("span", { className: "pill " + (arm.verified ? "ok" : "fail") }, arm.verified ? "PASS" : "FAIL"));
      card.appendChild(h2);
      const grid = el("div", { className: "check-list" });
      arm.verification.checks.forEach(chk => {
        const item = el("div", { className: "check-item" });
        item.appendChild(el("span", { className: "pill " + (chk.ok ? "ok" : "fail"), style: "margin-right:6px;" }, chk.ok ? "ok" : "FAIL"));
        item.appendChild(el("strong", {}, chk.name + ": "));
        item.appendChild(el("span", { style: "color:#cbd5e1;" }, chk.detail));
        grid.appendChild(item);
      });
      card.appendChild(grid);
      verList.appendChild(card);
    }
  });

  const charts = document.getElementById("charts-grid");
  charts.innerHTML = "";
  const titles = {
    accuracy_vs_cost: "Accuracy vs Cost (Pareto Frontier)",
    cost_breakdown: "Cost Attribution",
    token_breakdown: "Token Breakdown",
    latency_profile: "Latency Profile",
    error_taxonomy: "Error Taxonomy",
  };
  const parser = new DOMParser();
  Object.entries(data.svgs || {}).forEach(([key, svgText]) => {
    const card = el("div", { className: "card" });
    const h2 = el("h2");
    h2.appendChild(el("span", {}, titles[key] || key));
    const dl = el("button", { className: "secondary" }, "Download SVG");
    dl.addEventListener("click", () => {
      const blob = new Blob([svgText], { type: "image/svg+xml" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = key.replaceAll("_", "-") + ".svg";
      a.click();
    });
    h2.appendChild(dl);
    card.appendChild(h2);
    const frame = el("div", { className: "svg-frame" });
    const svgDoc = parser.parseFromString(svgText, "image/svg+xml");
    if (svgDoc.documentElement && svgDoc.documentElement.nodeName === "svg") {
      frame.appendChild(document.importNode(svgDoc.documentElement, true));
    }
    card.appendChild(frame);
    charts.appendChild(card);
  });
}

document.getElementById("btn-refresh-compare").addEventListener("click", loadComparison);

document.getElementById("btn-export-report").addEventListener("click", async () => {
  const dirs = document.getElementById("compare-dirs").value.trim();
  const { status, data } = await apiJson("/api/export-report", {
    method: "POST",
    body: JSON.stringify({ dirs }),
  });
  if (status === 200 && data.ok) {
    showStatus("compare-status", "Exported report (MD, JSON, 5 SVGs) to " + data.output_dir);
  } else {
    showStatus("compare-status", "Export failed: " + (data.error || "unknown"));
  }
});

async function init() {
  const { data } = await apiJson("/api/presets");
  presets = data.presets || [];
  const sel = document.getElementById("preset-select");
  sel.innerHTML = "";
  presets.forEach(p => sel.appendChild(el("option", { value: p.id }, p.label)));
  if (presets.length) populateForm(presets[0].spec);

  const pills = document.getElementById("env-pills");
  pills.innerHTML = "";
  Object.entries(data.env_status || {}).forEach(([k, present]) => {
    pills.appendChild(el("span", { className: "pill " + (present ? "ok" : "") }, `${k}: ${present ? "set" : "unset"}`));
  });
  document.getElementById("compare-dirs").value = (data.default_dirs || []).join(",");
  pollRuns();
}
init();
</script>
</body>
</html>
"""


class MemROIWebUI:
    """Loopback browser workstation for building, running, verifying, and plotting."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8787,
        output_root: Path | None = None,
        extra_dirs: Sequence[Path] = (),
    ) -> None:
        self.host = host
        self.port = port
        self.output_root = Path(output_root or (ROOT / "out")).resolve()
        self.extra_dirs = [Path(d).resolve() for d in extra_dirs]
        self._lock = threading.Lock()
        self._runs: dict[str, dict[str, Any]] = {}
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def list_presets(self) -> list[dict[str, Any]]:
        candidates: list[tuple[str, Path]] = []
        specs_dir = ROOT / "examples/specs"
        if specs_dir.is_dir():
            for p in sorted(specs_dir.glob("*.json")):
                candidates.append((f"specs/{p.name}", p))
        example = ROOT / "examples/experiment.example.json"
        if example.is_file():
            candidates.append(("examples/experiment.example.json", example))
        saved_dir = self.output_root / "specs"
        if saved_dir.is_dir():
            for p in sorted(saved_dir.glob("*.json")):
                candidates.append((f"saved/{p.name}", p))

        out: list[dict[str, Any]] = []
        for idx, (label, path) in enumerate(candidates):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict):
                out.append(
                    {
                        "id": f"p{idx}:{label}",
                        "label": label,
                        "path": str(path),
                        "spec": raw,
                    }
                )
        return out

    def default_dirs(self) -> list[str]:
        dirs = [str(self.output_root)]
        for extra in self.extra_dirs:
            s = str(extra)
            if s not in dirs:
                dirs.append(s)
        return dirs

    def _parse_dirs_param(self, raw_dirs: str | None) -> list[Path]:
        if raw_dirs and raw_dirs.strip():
            return [Path(part.strip()).expanduser() for part in raw_dirs.split(",") if part.strip()]
        return [Path(d) for d in self.default_dirs()]

    def start_run(self, raw_spec: dict[str, Any], *, resume: bool = False) -> dict[str, Any]:
        spec = experiment_spec_from_dict(raw_spec)
        run_id = uuid.uuid4().hex[:8]
        started = time.monotonic()
        entry: dict[str, Any] = {
            "run_id": run_id,
            "name": spec.name,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "elapsed_s": 0.0,
            "output_dir": str(self.output_root / spec.name),
            "result": None,
            "error": None,
        }
        with self._lock:
            self._runs[run_id] = entry

        def _worker() -> None:
            try:
                res = run_experiment(spec, self.output_root, resume=resume)
                with self._lock:
                    entry["status"] = "completed"
                    entry["result"] = res
                    entry["elapsed_s"] = round(time.monotonic() - started, 2)
                    entry["finished_at"] = datetime.now(timezone.utc).isoformat()
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    entry["status"] = "failed"
                    entry["error"] = f"{type(exc).__name__}: {exc}"
                    entry["elapsed_s"] = round(time.monotonic() - started, 2)
                    entry["finished_at"] = datetime.now(timezone.utc).isoformat()

        threading.Thread(target=_worker, daemon=True).start()
        return dict(entry)

    def get_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in reversed(list(self._runs.values()))]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._runs.get(run_id)
            return dict(row) if row is not None else None

    def start(self) -> str:
        if self._server is not None:
            return f"http://{self.host}:{self.port}"

        ui = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                del format, args

            def _send_html(self, status: int, html: str) -> None:
                body = html.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _send_json(self, status: int, payload: Any) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0:
                    return {}
                raw = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(raw, dict):
                    raise ValueError("request body must be a JSON object")
                return raw

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                path = parsed.path.rstrip("/") or "/"
                if path == "/":
                    self._send_html(200, _HTML_PAGE)
                    return
                if path == "/api/presets":
                    self._send_json(
                        200,
                        {
                            "presets": ui.list_presets(),
                            "env_status": _env_presence(),
                            "default_dirs": ui.default_dirs(),
                        },
                    )
                    return
                if path == "/api/runs":
                    self._send_json(200, {"runs": ui.get_runs()})
                    return
                if path.startswith("/api/runs/"):
                    run_id = path.split("/api/runs/", 1)[1]
                    row = ui.get_run(run_id)
                    if row is None:
                        self._send_json(404, {"error": "run not found"})
                    else:
                        self._send_json(200, row)
                    return
                if path == "/api/compare":
                    qs = parse_qs(parsed.query)
                    raw_dirs = (qs.get("dirs") or [""])[0]
                    dirs = ui._parse_dirs_param(raw_dirs)
                    bundles = discover_bundles(dirs)
                    if not bundles:
                        self._send_json(
                            404,
                            {"ok": False, "error": "no memroi-0.3 bundles found"},
                        )
                        return
                    comparison = compare_bundles(bundles, verify=True)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "bundles_found": [str(b) for b in bundles],
                            "comparison": comparison,
                            "markdown": render_markdown(comparison),
                            "svgs": _render_svgs_map(comparison),
                        },
                    )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path.rstrip("/")
                try:
                    body = self._read_json()
                except (ValueError, json.JSONDecodeError) as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return

                if path == "/api/validate-spec":
                    raw_spec = body.get("spec", body)
                    try:
                        spec = experiment_spec_from_dict(raw_spec)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "spec_sha256": spec.sha256(),
                            "normalized": spec.to_dict(),
                        },
                    )
                    return

                if path == "/api/save-spec":
                    raw_spec = body.get("spec", {})
                    try:
                        spec = experiment_spec_from_dict(raw_spec)
                        fname = _sanitize_filename(
                            str(body.get("filename") or spec.name or "experiment")
                        )
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    specs_dir = ui.output_root / "specs"
                    specs_dir.mkdir(parents=True, exist_ok=True)
                    dest = (specs_dir / fname).resolve()
                    if dest.parent != specs_dir.resolve():
                        self._send_json(400, {"ok": False, "error": "invalid target path"})
                        return
                    dest.write_text(
                        json.dumps(raw_spec, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "path": str(dest),
                            "spec_sha256": spec.sha256(),
                        },
                    )
                    return

                if path == "/api/run":
                    raw_spec = body.get("spec", body)
                    resume_flag = bool(body.get("resume", False))
                    try:
                        started = ui.start_run(raw_spec, resume=resume_flag)
                    except (ValueError, TypeError) as exc:
                        self._send_json(400, {"ok": False, "error": str(exc)})
                        return
                    self._send_json(200, started)
                    return

                if path == "/api/export-report":
                    dirs = ui._parse_dirs_param(
                        str(body.get("dirs") or "").strip() or None
                    )
                    bundles = discover_bundles(dirs)
                    if not bundles:
                        self._send_json(
                            404,
                            {"ok": False, "error": "no memroi-0.3 bundles found"},
                        )
                        return
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                    report_dir = ui.output_root / f"report-{stamp}"
                    write_comparison_report(bundles, report_dir, verify=True)
                    self._send_json(
                        200,
                        {
                            "ok": True,
                            "output_dir": str(report_dir),
                            "files": [p.name for p in sorted(report_dir.iterdir())],
                        },
                    )
                    return

                self._send_json(404, {"error": "not_found"})

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def __enter__(self) -> "MemROIWebUI":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

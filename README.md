# MemROI

An open benchmark for agent memory: does it hold the **current** state of
work, and does it cost less than putting the raw history into context?

## The question

Agent memory is useful only if (a) it preserves the current applicable state
rather than an old draft, and (b) it costs less than simply placing the raw
history in context. A memory system that is accurate but expensive, or cheap
but stale, fails the question.

## Three axes

Every adapter is measured on the same three axes, with no exceptions and no
privileged paths:

1. **Current-state accuracy** — correctness of the current applicable value
   after changes, rollbacks and supersession.
2. **Cost** — agent-side provider-reported cost in USD from the provider
   boundary; from v0.2 an adapter may also report memory token usage through
   `drain_usage()`, which the harness prices with the same pinned table. This
   is **not** a claim of full lifecycle cost: unmetered service work stays
   explicitly `unmetered`.
3. **ROI** — `cost per correct answer` and `token amplification` relative to
   `raw history` as the baseline.

Unlike retrieval or QA benchmarks, this tests value changes and supersession.
An old value may remain in the history; it must not be returned as current.
Probes are typed `expected` / `forbidden` fields scored by exact normalisation,
not by an LLM judge.

## The real corpus

Primary input: `data/memory-lifecycle-2026-11-22/`.

- **12 scenarios**, **24 probes**, **73 checked fields**
- **323 source rounds (3351 event rows in schema v3)**
- **1240 source messages**, **5 sessions**

It is a real continuous-history corpus published with minimal redaction under
CC BY 4.0. Four coverage groups: identity, knowledge evolution, execution,
delivery. Two checkpoints per scenario. The public `rubric.json` shares the
exact probe IDs with the corpus.

## What is measured

- Current/applicable field values after fact changes.
- Agent-side, provider-reported token usage, priced with a pinned, dated
  table and `Decimal` arithmetic. `total_usd` remains agent-side cost and is
  never silently mixed with memory cost.
- A v0.2 adapter may expose `drain_usage()`; if it returns explicit token
  usage the harness computes `memory_cost_usd`, sets `cost_scope:
  "agent+memory"` and `memory_cost_status: "adapter_reported"`. Alternatively,
  a service-side `ServiceMeteringProxy` (`harness/proxy.py` / `memroi-proxy`)
  can intercept memory-service `/chat/completions` and `/embeddings` traffic
  at the provider boundary (`cost_scope: "agent+memory"`, `memory_cost_status:
  "proxy_metered"`). No usage means `"agent_only"` / `"unmetered"`; baseline
  arms `raw_history` and `no_memory` (lower-bound control) are
  `"not_applicable"`. No USD is estimated from text length or from a vendor's
  own claim.
- Failed billed calls are included; one attempt (`max_attempts=1`) is used,
  so retry accounting is not exercised.
- `cost_per_correct_answer` and `token_amplification_vs_raw_history`, where
  amplification compares agent input tokens to the per-probe raw-history
  baseline.

## Raw history baseline

The baseline supplies the **full history accumulated up to the probe**, not a
sliding window. `top_k=8` is a retrieval limit for memory adapters; it does
not apply to the baseline, and `memory_cost_status` for `raw_history` is
`not_applicable`. In the offline mock self-test, `raw_history` gives exactly
`1.0` for `token_amplification_vs_raw_history` because the mock and the
baseline use the same character-based token estimate. With a real provider the
value can be `>1.0`: the metered prompt includes system and agent-view
overhead that the baseline estimate does not count. The baseline and the
input-token formula are correct; this is not a metric error.

## Plain session baselines (canonical basic protocol)

Plain Chat Completions is the canonical basic protocol: `system`, optional
memory, one `user` with a deterministically reduced public probe prompt, and
one free-text answer per probe. The reducer (`reduced_v1`) removes
action-task scaffolding (`through its action`, `Initial observation`,
`Available actions`) while preserving the Goal, format hints and
`Response fields`. Data files are never rewritten; calls record what was
removed. Three arms are `no_memory` (0 injections), `raw_history` (verbatim
schema v3 prefix, 1M context window, visible overflow) and `sqlite_fts5`
(one `developer` injection with FTS5 BM25, `top_k=8`, optional one-shot
`developer→system` fallback). Scoring is deterministic keyed/JSON/positional
extraction: `unparseable` maps to `manual_review`, never to `incorrect`, and
there is no LLM judge.

```bash
python tools/run_session_baselines_plain.py --config examples/session-baselines-plain/mini.json
python tools/run_session_baselines_plain.py --config examples/session-baselines-plain/real-offline.json
```

The action-task contour below remains a parity mode with an explicit
`protocol: "action_task"` label; `protocol: "plain"` is written in plain
manifests and bundles. See `docs/PLAIN_SESSION_BASELINES.md`.

**Deprecated (not removed):** the legacy event/station contour
(`harness/station.py`, `harness/agent.py` `<system-reminder>`,
`tools/run_memory_lifecycle.py`, legacy `verify_bundle`) is kept for backward
compatibility but is no longer the recommended basic protocol. New work
should use the plain canon above.

## Action-task session baselines

A separate, additive contour runs the same action-task protocol as the
LedgerMind benchmark: a system prompt, a compact task JSON user message, then
alternating assistant action JSON and user action-result JSON messages. Memory
is injected inside `action_history` immediately after `initial_observation`;
there are no developer messages, reminder tags or JSON suffixes. Actions use
the v3 envelope (`action`, `parameters`, `summary`), `finish` is always last
and carries all requested fields, and scoring uses typed assertion rules with
`correct` / `incorrect` / `manual_review` statuses (a review is not a success).

Three arms are available: `no_memory`, `raw_history` (one compact event chunk,
bounded by `context_budget_tokens`, no silent truncation) and `sqlite_fts5`
(local FTS5, `top_k=8`, whole-record snippets in a 4096-token injection).
Runs are offline by default with a recording mock provider; live Chat
Completions require explicit `mode: live`, `allow_live`, a model, a positive
budget cap and `max_calls`, with a budget check before every call.

```bash
python tools/run_session_baselines.py --config examples/session-baselines/mini.json
```

Each arm writes `manifest.json`, `metrics.json`, `probes.jsonl` and
`calls.jsonl`; these bundles use a dedicated `verify_action_bundle` checker,
not the legacy `verify_bundle`. The mini config is an offline self-test: its
task/rubric are derived from public rubric fields (`task_derived: true`), not
an accuracy result. The real corpus keeps its frozen `action_task` and
`assertion_rubric`. The protocol is a compatible reimplementation in MemROI;
no LedgerMind source is imported. Its bundles carry `protocol: "action_task"`
and it remains the platform-parity mode, not the basic-run canon.

## What is not measured

- Open-ended prose quality or general helpfulness.
- Latency, throughput, storage footprint or recall on a held-out set.
- Semantic similarity of retrieved fragments.
- Tool-call trajectory/action-execution quality: v0.1/v0.2 scores the recorded
  field values, not the trajectory.
- Independent human adjudication or repeated-run variance (v0.1/v0.2).
- Any commercial product's internal, non-public behaviour.

A deterministic offline answer fixture exists to exercise the harness; its
24/24 and 3/3 results are **harness self-tests**, not accuracy results.

## Quick start

Requires Python 3.10+. The core has no mandatory third-party dependencies.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .   # optional; offline installs may fail — run from the source tree
python tools/redact_corpus.py --check

# 1. Real corpus, baseline adapter (offline, no keys)
python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter raw_history --output /tmp/memroi-real-raw.json

# 2. Synthetic quick start (CC0, no real data)
python examples/mini-15-rounds/run.py --adapter raw_history \
  --output /tmp/memroi-mini-raw.json
python examples/mini-15-rounds/run.py --adapter no_memory \
  --output /tmp/memroi-mini-nomem.json
MEMROI_ZEP_MOCK=1 python examples/mini-15-rounds/run.py --adapter zep \
  --output /tmp/memroi-mini-zep.json

# 3. Mem0 through the compose stack in lab/ (optional, needs Docker)
cd lab && cp .env.example .env
# Fill OPENAI_API_KEY, JWT_SECRET and ADMIN_API_KEY in lab/.env first:
# the <set-...> placeholders will not start the service.
docker compose up -d && ./scripts/wait_mem0.sh && cd ..
python examples/mini-15-rounds/run.py --adapter mem0 \
  --output /tmp/memroi-mini-mem0.json
cd lab && docker compose down
```

`pip install -e .` is optional: the core and tests are standard library only,
so every command above also works by running Python from the source tree. When
installed via `pip install -e .`, the `memroi` and `memroi-proxy` CLI
entrypoints are also available.

### One-command CLI & Browser UI

Configure once (`memroi init` writes `.env.memroi` with `0600` permissions), drive
benchmarks visually in the browser (`memroi ui --open`), or run declarative
`ExperimentSpec` presets directly from the CLI:

```bash
# Browser Workbench (Experiment Builder, live monitor, 5 charts, Bundle Verifier)
python -m harness.cli ui --open

# Quick single-command runs & diagnostics
python -m harness.cli init
python -m harness.cli run --suite mini --adapter no_memory,raw_history \
  --preset openrouter --model meta/muse-ember --api-key-env OPENROUTER_API_KEY \
  --budget 0.05
python -m harness.cli doctor
python -m harness.cli verify

# Declarative v0.3 station experiments (supports --resume and execution.repeats > 1)
python -m harness.cli experiment examples/specs/01-offline-mock-mini.json --output out/
python -m harness.cli experiment examples/specs/05-custom-http-generic.json --output out/ --resume

# Independent verification & 5-chart Markdown + SVG comparison report
python -m harness.cli verify-bundle out/
python -m harness.cli compare out/ --output out/report/

# Scaffold and load external memory adapters without modifying core files
python -m harness.cli scaffold-adapter my_memory --output my_memory_adapter.py
```

#### Declarative presets & custom memory plug-ins

- Ready-to-edit templates live in `examples/specs/`:
  - `01-offline-mock-mini.json` — zero-key offline self-test on the mini suite;
  - `02-openrouter-baselines-mini.json` — live `no_memory` vs `raw_history`;
  - `03-openrouter-proxy-matrix-mini.json` — multi-arm `ServiceMeteringProxy` comparison;
  - `04-real-corpus-matrix.json` — full 323-round / 24-probe real corpus template;
  - `05-custom-http-generic.json` — generic configurable REST memory adapter (`http_generic`).
- Plug in any external adapter without touching `memroi` source using either
  `"adapter": "http_generic"` (configured via `adapter_options`: paths, auth headers,
  response JSON path) or `"adapter": "my_pkg.adapter:MyAdapter"` /
  `"/path/to/adapter.py:MyAdapter"`. Generate a compliant starter via
  `memroi scaffold-adapter <name>`.
- Set `"repeats": N` in `execution` to run `N` isolated replicates (`rep-1..rep-N`),
  compute pooled + per-run `variance` (`mean`, `std`, `min`, `max`), and render
  horizontal/vertical error bars in `accuracy-vs-cost.svg`.
- Pass `--resume` to `memroi experiment` to continue an interrupted run from
  per-scenario `checkpoint.json` state while stitching OpenRouter key-usage billing
  segments cleanly via `combine_key_usage_segments()`.

### Live v0.3.0 Smoke Showcase (`mini` suite)

Six live memory systems (`ledgermind`, `cognee`, `mem0`, `reme`, `hindsight`,
`supermemory_local`) were executed end-to-end on `examples/mini-15-rounds/`
through `ServiceMeteringProxy` (`cost_scope: "agent+memory"`, `Cross-arm parity:
PASS`, all bundles `[PASS]` under `memroi verify-bundle`):

![Mini v0.3.0 Accuracy vs Cost](results/mini-v0.3-smoke/accuracy-vs-cost.svg)

![Mini v0.3.0 Cost Breakdown](results/mini-v0.3-smoke/cost-breakdown.svg)

- Full table & 5-chart bundle: [results/mini-v0.3-smoke/comparison.md](results/mini-v0.3-smoke/comparison.md)
  *(operational & metering verification on the 3-probe CC0 suite; full
  323-round real-corpus runs with `repeats >= 3` are planned next)*.
- Technical architecture & findings: [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md)
- Memory system architecture profiles & failure-mode analysis: [docs/SYSTEM_PROFILES.md](docs/SYSTEM_PROFILES.md)
- Open-research & v1.0 grant proposal: [docs/GRANT_PROPOSAL.md](docs/GRANT_PROPOSAL.md)

`raw_history` needs no keys. The `mem0` adapter is a thin standard-library
HTTP client: it sends the runtime key as `X-API-Key`, read from
`MEMROI_MEM0_API_KEY` (never committed). The compose stack sets
`AUTH_DISABLED=false` in `lab/.env.example`, so the service requires a key:
set `MEMROI_MEM0_API_KEY` to the key configured for the service.
`OPENAI_API_KEY` there belongs to the Mem0 service, not to this harness.
A live Mem0 run was **not** verified in this environment (no service image or
key): if the service or a key is
unavailable, `MEMROI_MEM0_MOCK=1` uses an in-process fallback and the report
is labelled `adapter_mode: "fallback"`. A fallback run is **not** a Mem0
result.

## v0.2 adapter preview

v0.2 is an **adapter preview**, not a leaderboard. All eight arms use the same
corpus, rubric, evaluator and offline mock provider. Live services, keys and
Docker are **deferred to v0.2.x**; every preview run below is a harness
self-test with `self_test: true`, not an accuracy measurement.

| Adapter | Version | License | Live status | Preview mode | Key deviation |
|---|---|---|---|---|---|
| `raw_history` | 0.1.0 | Apache-2.0 (harness code) | not a service | baseline + mock provider | full history, no `top_k` |
| `mem0` | 2.2.1 (OSS) | Apache-2.0 | deferred to v0.2.x | fallback | memory usage unmetered |
| `reme` | 0.4.2.3 | Apache-2.0 | deferred to v0.2.x | fallback | `limit` instead of `top_k`; index wait unverified |
| `cognee` | 1.6.10 | Apache-2.0 | deferred to v0.2.x | fallback | pilot `topK` 6 to 8; keyless 1024d |
| `hindsight` | 1.2.3 | MIT | deferred to v0.2.x | fallback | token `budget`/`max_tokens`, no `top_k` |
| `supermemory_local` | 0.0.9 | public repo MIT; service binary proprietary/lite (SPDX unverified) | deferred to v0.2.x | fallback | `limit`, threshold 0.0, v5 vs pilot v4, local 768d |
| `claude_mem` | 16.0.4 | Apache-2.0 | deferred to v0.2.x | fallback | `limit`, mixed results, 384d, version drift |
| `ledgermind` | 5.0.0 | BUSL-1.1 (`local/`); Apache-2.0 elsewhere; closed Core | owner-only, deferred to v0.2.x | fallback | `limit`, RawRound schema, closed Core |

Run any arm offline from the source tree (Python 3.10+, standard library
only):

```bash
python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter raw_history --output /tmp/memroi-real-raw.json

python examples/mini-15-rounds/run.py --adapter raw_history \
  --output /tmp/memroi-mini-raw.json
MEMROI_MEM0_MOCK=1 python examples/mini-15-rounds/run.py --adapter mem0 \
  --output /tmp/memroi-mini-mem0.json

MEMROI_REME_MOCK=1 python examples/mini-15-rounds/run.py \
  --adapter reme --output /tmp/memroi-mini-reme.json
MEMROI_COGNEE_MOCK=1 python examples/mini-15-rounds/run.py \
  --adapter cognee --output /tmp/memroi-mini-cognee.json
MEMROI_HINDSIGHT_MOCK=1 python examples/mini-15-rounds/run.py \
  --adapter hindsight --output /tmp/memroi-mini-hindsight.json
MEMROI_CLAUDE_MEM_MOCK=1 python examples/mini-15-rounds/run.py \
  --adapter claude_mem --output /tmp/memroi-mini-claude-mem.json
MEMROI_LEDGERMIND_MOCK=1 python examples/mini-15-rounds/run.py \
  --adapter ledgermind --output /tmp/memroi-mini-ledgermind.json
MEMROI_SUPERMEMORY_MOCK=1 python examples/mini-15-rounds/run.py \
  --adapter supermemory_local --output /tmp/memroi-mini-supermemory.json
```

The preview bundles under `results/preview-v0.2/` are generated by
`python tools/make_preview_bundles.py` and checked with
`python tools/make_preview_bundles.py --check`. They are labelled
`adapter_mode`, `parity_status: "non-parity"`, `result_status: "self_test"`
and carry no probe answers. None of them is a live result or a leaderboard
entry. See `results/README.md` and `SUBMISSIONS.md`.

In addition to the eight frozen v0.2 preview arms above, `adapters/` now also
includes `no_memory` (lower-bound control baseline returning empty context)
and `zep` (Zep CE `0.27.2`, Apache-2.0, `v1`/`v2` REST + offline fallback via
`MEMROI_ZEP_MOCK=1`). The eight `results/preview-v0.2/` bundles remain the
frozen v0.2 preview set.

License and neutrality notes: ReMe, Cognee and Claude-Mem are Apache-2.0;
Claude-Mem's earlier third-party license claim was disproved by the pinned
tag. Hindsight is MIT. Supermemory's public repository is MIT but its server
binary is proprietary/lite (SPDX unverified, 10k-document limit) and the
pilot `v3`/`v4` endpoints sunset on 2026-12-31. LedgerMind's `local/` is
BUSL-1.1, its closed Core is required for any live run, and that run is
owner-only; see the COI disclosure below. No third-party code is vendored.

## Minimal redaction policy

Two rules only: an absolute home-directory username becomes `<user>`, and a
real live secret (if found, after rotation) becomes `<secret>`. Paths, ids,
errors, tool-call fragments, long contexts, technical names, the court
template and the client-site example are preserved. See `REDACTION.md` and
`DATA_PROVENANCE.md`; `python tools/redact_corpus.py --check` verifies the
result offline.

## Charitable purpose & independence

MemROI is built for open research and public-interest evaluation of agent
memory. It is not a purchase funnel. The harness, protocol, real corpus,
synthetic corpus and docs are independently usable without acquiring any
commercial product. No arm is given privileged budgets, data paths or
metrics. Licensing follows open-source code plus Creative Commons content;
see `LICENSING.md`.

## Author & Disclosure

Stanislav — owner of the project. The author also maintains LedgerMind; one
archived pilot arm uses it. Its `local/` is BUSL-1.1, the Rust Core is closed
and any live run is owner-only. This conflict of interest is disclosed in
`GOVERNANCE.md`. The pilot is the author's run and is not a leaderboard; no
v0.2 preview bundle is a competitive result.

## Limitations

- Real corpus is a development set, not held out; consent is documented by
  the author, without independent privacy review.
- One run per arm in the archive; no variance, no external reproduction.
- No public leaderboard in v0.1 or v0.2; no claims of an "industry standard".
- The offline answer fixture is a harness test, not a model evaluation.
- `total_usd` is agent-side only unless an adapter explicitly reports memory
  usage; it is never a full lifecycle cost claim. All v0.2 preview bundles
  are unmetered offline self-tests.
- Mem0 service-side details depend on the upstream stack and version; a live
  Mem0 run was not verified in this release environment.

## Roadmap

- **v0.1** — real corpus, harness, `raw_history`, Mem0, synthetic quick start,
  redaction, provenance, docs.
- **v0.2** — eight-arm adapter preview, optional usage hook, deterministic
  fallback bundles, notices. No live results and no leaderboard.
- **v0.2.x** — added `no_memory` lower-bound control, `zep` HTTP adapter,
  render-time field contracts for frozen probes, hardened
  `OpenAICompatibleProvider`, `ServiceMeteringProxy` with Identity Firewall
  (`harness/proxy.py`), OpenRouter key-usage billing reconciliation
  (`harness/billing.py`), and `memroi`/`memroi-proxy` CLI entrypoints.
- **v0.3.0 (current release)** — scientific station runner
  (`harness/station.py`) with 5-file `memroi-0.3` bundles (`manifest.json`,
  `metrics.json`, `probes.jsonl`, `calls.jsonl`, `billing.json`), 3-layer cost
  accounting, `verify-bundle` & 5-chart `compare` reports, local Browser UI
  (`memroi ui`), `http_generic` + external `module:Class` plugin SDK +
  `scaffold-adapter`, `execution.repeats` multi-run variance with SVG error bars,
  and crash-resilient `--resume` scenario checkpointing.
- **v1.0** — held-out split, independent maintainers, advisory board,
  external reproductions and leaderboard governance.

## Archive appendix

The internal pilot is archived at
`results/pilot-2026-11-22/README.md` with the banner
**Internal pilot, author's run, not a leaderboard**. Its archived chart is
`results/pilot-2026-11-22/accuracy-vs-cost.svg`. It is not the headline table
of this README.

## Licensing

Code Apache-2.0; docs, results and the real corpus CC BY 4.0; synthetic
example CC0 1.0. Trademark and third-party notes in `LICENSING.md` and
`THIRD_PARTY_NOTICES.md`.

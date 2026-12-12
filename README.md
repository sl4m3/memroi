# MemROI

An open benchmark for agent memory: does it hold the **current** state of
work, and does it cost less than putting the raw history into context?

## The question

Agent memory is useful only if (a) it preserves the current applicable
state rather than an old draft, and (b) it costs less than simply placing
the raw history in context. A memory system that is accurate but
expensive, or cheap but stale, fails the question.

## The one protocol: Codex-style action-task sessions

MemROI has a single runner and a single wire protocol, modelled on a
coding-agent (Codex-style) action loop:

- a system prompt, one compact task JSON user message, then alternating
  assistant action JSON and user action-result JSON messages;
- actions use the v3 envelope (`action`, `parameters`, `summary`);
  `finish` is always last and carries all requested fields;
- memory is injected inside `action_history` immediately after
  `initial_observation` — there are no developer messages, reminder
  tags, or suffixes;
- the simulator is deterministic; answers are checked by code first.
  Deterministic matching (`canonical-v1`) ignores presentation only —
  case, Unicode forms, quotes or backticks at either end, trailing
  punctuation and unit spellings (`50 pixels` = `50px`) — and different
  values stay incorrect. The semantic judge then only reviews
  literally incorrect `closed_literal` fields and can only upgrade them;
  every judged result keeps the literal-only outcome next to it (see
  "Live runs" and `docs/EVALUATION_INTEGRITY.md`). Typed assertion rules
  remain the rubric inputs and hard guards to the judge. The current corpus
  (`data/memory-lifecycle-2026-11-22/`, rubric v3, protocol v5) has no
  `manual_review`: fields are literal/typed-quantity/csv-set only and the
  sole canonical refusal is `unknown`. Legacy rubric v2 / protocol v4
  bundles remain verifiable under the preserved legacy branch.

This is a compatible reimplementation of the observable LedgerMind
benchmark protocol in MemROI; no LedgerMind source is imported
(see `THIRD_PARTY_NOTICES.md`).

## Arms

Every arm runs under the same agent, model, budget and metering; only
the memory differs. The benchmark puts no cap on what a memory system
injects: each one injects what it delivers under its own developer
limits, and a memory without a limit has none. Only the `sqlite_fts5`
baseline, which has no developer of its own, keeps a fixed 4096-token
injection budget (`memory_injection_budget_tokens`).

Built-in arms (no extra installs, run offline with the recording mock):

- `no_memory` — lower-bound control, no injection;
- `raw_history` — the whole checkpointed event prefix, bounded by
  `context_budget_tokens` (the model's context window), never silently
  truncated: overflow is a visible `context_overflow` probe;
- `sqlite_fts5` — local FTS5 BM25 retrieval, `top_k=8`, whole-record
  snippets inside a 4096-token injection budget.

External memory systems (live only; each has a sidecar template in
`configs/` with secrets by reference only):

- `mem0_oss` — mem0 OSS in-process (`pip install '.[mem0]'`, pinned
  `mem0ai==2.2.1`), fed the history in order, recall through the
  `codex_plugin` profile (mem0 Codex plugin 0.3.3: no search for prompts
  under 20 characters, query cut at 6000, context cut at 4000 characters)
  (`configs/mem0_oss.json`);
- `ledgermind` — LedgerMind through its own Codex hooks and core binary
  (`configs/ledgermind.json`);
- `reme` — ReMe through its native Codex hook, pinned container image
  (`configs/reme.json`);
- `hindsight` — Hindsight coding-agent plugin with its native transcript
  feeding, pinned images (`configs/hindsight.json`);
- `cognee` — Cognee Codex plugin with PostToolUse feeding and a delayed
  cognify barrier, pinned image (`configs/cognee.json`);
- `claude_mem` — claude-mem 17.3.5 (npm `claude-mem`) through its own
  Codex hooks, local worker and local Chroma (no MCP tools for the agent),
  one install per scenario
  (`configs/claude_mem.json`, [docs/CLAUDE_MEM.md](docs/CLAUDE_MEM.md)).
- `memobase` — Memobase self-hosted (the developer's own docker stack:
  pinned `ghcr.io/memodb-io/memobase:0.0.42`, `pgvector/pgvector:pg17`,
  `redis:7.4`) driven by the official SDK (`pip install '.[memobase]'`,
  pinned `memobase==0.0.27`): each history record goes in as a
  `ChatBlob` with its real message times, the stage ends with the
  product's own `flush`, and the probe injects `user.context()` at its
  shipped default of 1000 tokens (`configs/memobase.json`). Memobase Cloud is
  never used.
- `honcho` — Honcho's Codex plugin (`@honcho-ai/codex-honcho`) against a
  self-hosted Honcho server (API, deriver, Postgres with pgvector, Redis)
  in Docker, pinned images; no Honcho cloud (`configs/honcho.json`).
- `letta` — Letta Code on its local backend: `letta dream` over the
  history at each probe checkpoint, the probe gets the dreamed agent's
  core memory as Letta Code compiles it, pinned image
  (`configs/letta.json`).
- `supermemory` — Supermemory Local (`supermemory-server` 0.0.9, pinned
  by version and sha256) with the official `codex-supermemory` plugin
  (1.2.1, pinned hook digests) talking to it over local REST v5: the
  plugin's own Stop hook saves each turn, the barrier waits for the
  server's own processing and dreaming, and each probe reads the plugin's
  SessionStart profile and UserPromptSubmit recall in a fresh session
  (`configs/supermemory.json`). The server's memory model is the run's
  model through the metering proxy, with `memory_reasoning_effort`;
  embeddings are the server's built-in local model. No cloud service is
  used.
- `graphiti` — Graphiti (graphiti-core 0.32.0) set up as its MCP server
  1.1.5 does, on FalkorDB, one episode per round
  (`pip install '.[graphiti]'`, `configs/graphiti.json`,
  [docs/GRAPHITI.md](docs/GRAPHITI.md)).
- `langmem` — LangChain LangMem in-process (`pip install '.[langmem]'`,
  pinned `langmem==0.0.30`): the background memory manager
  (`create_memory_store_manager`, background-quickstart wiring: fixed
  `("memories",)` namespace, every other factory argument at its shipped
  default) reads each finished turn into an indexed `InMemoryStore`, and
  the probe injects the `store.search` hits (shipped default limit 10;
  the scenario `top_k=8` is not applied) (`configs/langmem.json`).

The built-in arms keep the benchmark runnable with no keys and no
services. Deferred axes and the leaderboard model are sketched in
`docs/BENCHMARK_STANDARD_IDEAS.md` and `GOVERNANCE.md`.

## What is measured

- **Current-state accuracy** — correctness of the current applicable
  value after changes, rollbacks, and supersession. Probes are typed
  `expected` / `forbidden` fields; an old value may remain in history
  but must not be returned as current.
- **Cost** — agent-side, provider-reported token usage priced with the
  config's pinned rates (`Decimal`-style accounting in the provider
  records; failed billed calls are included). Live providers acquire
  TPM/RPM quota before every HTTP attempt (`provider_rpm` /
  `provider_tpm`) and the budget guard reserves each call slot
  atomically (`BudgetGuard.reserve()`), so parallel workers cannot
  overspend `max_calls`.
- **ROI** — cost per correct answer and token usage relative to the
  `raw_history` baseline (see `metrics.json` per arm).

Not measured: open-ended prose quality, latency-as-ranking (latency is
recorded in calls, not scored), semantic similarity of retrieved
fragments, or tool-execution quality beyond the recorded field values.

## Corpus

Primary input: `data/memory-lifecycle-2026-11-22/` — a real
continuous-history corpus (`sessions.json` + `rubric.json`, schema v4)
published with minimal redaction under CC BY 4.0:

- **12 scenarios**, **24 probes**, **110 checked fields**
- **323 source rounds**, **1240 source messages**, **5 sessions**

The CC0 synthetic quick start lives in `examples/mini-15-rounds/`
(3 probes; its tasks are derived from the public rubric —
`task_derived: true` — so mini results are harness self-tests, never
accuracy claims). See `DATA_PROVENANCE.md` and `REDACTION.md`.

## Quick start

Requires Python 3.10+. The core has no third-party dependencies;
everything below runs from the source tree.

```bash
# Offline verification (no keys, no network): the test suite drives the
# recording-mock contour on the mini fixture and the real corpus.
pytest tests/ -q

# Offline end-to-end run of the three built-in arms on the mini fixture
# (recording mock, no keys); bundles land in ./out/offline-mini/.
python tools/run_session_baselines.py --config configs/offline-mini.json

# Live runs: every shipped scenario config is live; launching one
# requires the keys and gates described in "Live runs" below.
python tools/run_session_baselines.py \
  --config configs/scenarios/mini.json

python tools/run_session_baselines.py \
  --config configs/scenarios/all.json
```

Each arm writes `manifest.json`, `metrics.json`, `probes.jsonl`, and
`calls.jsonl` under the config's `out_dir`, labelled
`protocol: "action_task"` and checked by the dedicated
`verify_action_bundle` verifier in
`harness/session_action_baselines.py`. That verifier checks layout and
labels only; to check that a bundle's score actually follows from its
evidence, run the scoring audit, which replays every probe's actions
through the simulator, re-scores them against the published rubric
(re-applying stored judge verdicts) and recomputes the score-bearing
evaluation keys and metrics listed in `harness/bundle_audit.py`:

```bash
python tools/audit_bundle.py <out_dir>/<name> \
  --data-dir data/memory-lifecycle-2026-11-22
```

It exits non-zero if the probe set, any re-derived evaluation key,
judge aggregate, token total or data digest does not re-derive, and
never calls a provider. `costs.cost_usd` is not re-derived: the
runner's guard total also settles judge and memory-backend spend that
never enters `calls.jsonl` (see `harness/bundle_audit.py`).

To compare arms, `python tools/summarize_run.py <out_dir>/<name>`
writes `summary.json` beside the arm bundles and prints, per arm,
probes passed, fields correct, cost, cost per passed probe and per
correct field, and cost relative to `raw_history`. An arm whose metrics
say its memory calls were not fully priced (mem0 extraction today) is
marked, because its cost is only a lower bound. An arm whose metered
memory calls came back almost entirely from the provider's prompt cache
(fewer than 512 uncached input tokens per memory call on average, with
at least half of input tokens cached) is
marked `w`: an earlier run of the same arm left its prompts in the cache,
so its memory cost is understated and it is not compared with
`raw_history`; rerun it once the cache has expired. A per-run
`prompt_cache_key` does not prevent this, because the provider shares
cached prefixes across keys. `tools/audit_bundle.py` prints the same
finding as a `warn:` line without failing the score audit.

Launching is always `--config <one file>` — there are no other CLI
arguments. Ten canonical scenario configs are shipped, all of them
live:

| Config | Mode | Corpus | Arms | Purpose |
| --- | --- | --- | --- | --- |
| `configs/scenarios/mini.json` | live | `examples/mini-15-rounds/` | all six arms (legacy three + `mem0_oss` + `ledgermind` + `reme`) | Live smoke run on the mini fixture; `budget_cap_usd` 3.0. |
| `configs/scenarios/all.json` | live | `data/memory-lifecycle-2026-11-22/` | all six arms (legacy three + `mem0_oss` + `ledgermind` + `reme`) | Full live run on the current corpus; `budget_cap_usd` 3.0. |
| `configs/scenarios/all-baselines.json` | live | `data/memory-lifecycle-2026-11-22/` | `no_memory`, `raw_history`, `sqlite_fts5` | Baselines block of the all-size live run (no `mem0_file`/`ledgermind_file`/`reme_file` sidecars); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-mem0.json` | live | `data/memory-lifecycle-2026-11-22/` | `mem0_oss` | mem0 block of the all-size live run (`mem0_file` sidecar, no `ledgermind_file`); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-ledgermind.json` | live | `data/memory-lifecycle-2026-11-22/` | `ledgermind` | LedgerMind block of the all-size live run (`ledgermind_file` sidecar, no `mem0_file`); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-reme.json` | live | `data/memory-lifecycle-2026-11-22/` | `reme` | ReMe block of the all-size live run (`reme_file` sidecar, no `mem0_file`/`ledgermind_file`); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-hindsight.json` | live | `data/memory-lifecycle-2026-11-22/` | `hindsight` | Hindsight run on the current corpus (`hindsight_file` sidecar); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-cognee.json` | live | `data/memory-lifecycle-2026-11-22/` | `cognee` | Cognee run on the current corpus (`cognee_file` sidecar); `budget_cap_usd` 10.0. |
| `configs/scenarios/all-claude-mem.json` | live | `data/memory-lifecycle-2026-11-22/` | `claude_mem` | claude-mem run on the current corpus (`claude_mem_file` sidecar); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-memobase.json` | live | `data/memory-lifecycle-2026-11-22/` | `memobase` | Memobase (self-hosted) run on the current corpus (`memobase_file` sidecar); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-honcho.json` | live | `data/memory-lifecycle-2026-11-22/` | `honcho` | Honcho run on the current corpus (`honcho_file` sidecar); `budget_cap_usd` 10.0. |
| `configs/scenarios/all-letta.json` | live | `data/memory-lifecycle-2026-11-22/` | `letta` | Letta Code + dream on the current corpus (`letta_file` sidecar); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-supermemory.json` | live | `data/memory-lifecycle-2026-11-22/` | `supermemory` | Supermemory Local run on the current corpus (`supermemory_file` sidecar). |
| `configs/scenarios/all-graphiti.json` | live | `data/memory-lifecycle-2026-11-22/` | `graphiti` | Graphiti run on the current corpus (`graphiti_file` sidecar); `budget_cap_usd` 3.0. |
| `configs/scenarios/all-langmem.json` | live | `data/memory-lifecycle-2026-11-22/` | `langmem` | LangMem run on the current corpus (`langmem_file` sidecar); `budget_cap_usd` 3.0. |

The block configs (`all-baselines.json`, `all-mem0.json`,
`all-ledgermind.json`, `all-reme.json`) split the six-arm `all.json` run
by arm group so each block can be launched (and budgeted) separately;
`all-hindsight.json`, `all-cognee.json`, `all-claude-mem.json`,
`all-honcho.json`, `all-letta.json`, `all-supermemory.json`,
`all-graphiti.json`, `all-langmem.json` and `all-memobase.json` run
the newest arms, which `all.json` and `mini.json` do not include yet. All fifteen configs
declare `workers` and `budget_cap_usd` explicitly in the scenario file
(a scenario-level `generation_concurrency` is a retired knob that the
runner ignores; LedgerMind's own sidecar still sets it), and set `judge_enabled: true` there;
the loader rejects a live config that omits any of them (or does not
enable the semantic judge) instead of silently falling back to defaults.

## Live runs

Live Chat Completions require explicit gates in a self-contained JSON
config (see `configs/scenarios/mini.json`):
`mode: live`, `allow_live: true`, a model, a positive
`budget_cap_usd`, `max_calls`, `api_key_env`, an explicit
`reasoning_effort`, and `judge_enabled: true`, with a budget check
before every call. `judge_enabled: true` is mandatory for live configs:
benchmark results are scored only by the semantic judge
(rounds → probe → judge), and the loader does not support a literal
scoring path for live configs — a missing or `false` `judge_enabled` is
rejected at load time. Judge settings live only in the scenario overlay;
without an explicit `judge_model` the judge falls back to the config's
`model` (from `configs/provider.json`). A judge that is the agent's own
model must be declared with `judge_allow_same_model: true` (the shipped
configs do, because the judge only confirms format equivalence of exact
values); the manifest records `same_model_as_agent`, and `metrics.json`
reports `literal_probes_passed` next to `judged_probes_passed`. Set
`repeats: <n>` to run the same configuration n times: each repeat is a
full run named `<name>-rep<i>` (the budget cap applies per repeat), and
`<out_dir>/<name>-repeats.json` reports pass^k and pass@k per arm. The
canonical live configs target the direct Meta Model API
(`https://api.meta.ai/v1`, model `muse-ember-1.1`, no route pin, flat
`reasoning_effort`, rates input $0.07/M and output $0.35/M tokens).
The key is read from the environment variable named by `api_key_env`
(`MODEL_API_KEY`) or from the file named by `provider_token_file`,
and is never written to a bundle. Offline mock runs construct no
network client. Live runs of **every arm** retain their full traces
(probe stores, server homes, telemetry, spool and transcripts) in
the run work directories after every run, success or error alike —
one global retention policy for all arms (the `KEEP_STORE_DEFAULT`
constant in `harness/run_retention.py`, never overridden per arm on
the shipped path); the bundle is a summary, not the sole evidence.

### Machine-specific settings

The shipped configs hold no machine paths or secrets. Where a value
depends on the machine (plugin checkouts, the directory of token files,
the local embeddings and reranker endpoints), the config writes a
placeholder such as `${MEMROI_SECRETS_DIR:-~/Проекты/ledgermind/ledgermind-platform/deploy/secrets}`:
the environment variable wins when set, otherwise the default after
`:-` is used (`${NAME}` without a default is a load error naming the
variable). `.env.example` lists every variable with its default; copy
it to `.env` (git-ignored), edit it, and load it with
`set -a; . ./.env; set +a` before a live run. Token values themselves
belong in those token files or in the key variables named in the
configs, never in a tracked file.

### Supermemory setup

The `supermemory` arm runs Supermemory Local, the developer's
self-hosted server, and the plugin's own hook scripts with `node`.
Nothing is installed into your real `~/.codex` and no Supermemory
account or cloud key is needed. Each run starts one server on
`127.0.0.1` with a fresh data directory under the run's output folder;
each scenario family gets its own throwaway `HOME` with the plugin's
`~/.codex/supermemory.json` (installer defaults plus `baseUrl` and
`apiVersion: "v5"`, as the plugin README's "Configure local REST"
says) and its own container tag, so families never read each other's
memory. Writes go only to that canonical container; the plugin's reads
also consult legacy tags derived from the git-root cwd path, which the
harness keeps empty (unique per-family cwd with git discovery ceiled
at the run workdir) — still use a dedicated Supermemory account/key
whenever the plugin is pointed at any non-local or shared server.

1. Install Supermemory Local 0.0.9. Either use the developer's
   installer (`npx supermemory local`, or
   `curl -fsSL https://supermemory.ai/install | bash`), which puts the
   binary at `~/.supermemory/bin/supermemory-server`, or download
   `supermemory-server-<platform>` from the `server-v0.0.9` release on
   GitHub and point `SUPERMEMORY_SERVER_BIN` at it. The binary's sha256
   is pinned per platform in `configs/supermemory.json`, so another
   version fails at server start (`verify_binary` checks the pin when
   the local server starts).
2. Unpack the pinned plugin release into `SUPERMEMORY_PLUGIN_ROOT` and
   keep the tarball next to it (its digest is checked):

   ```bash
   mkdir -p ~/Проекты/codex-supermemory-1.2.1 && cd ~/Проекты/codex-supermemory-1.2.1
   npm pack codex-supermemory@1.2.1
   tar xzf codex-supermemory-1.2.1.tgz --strip-components=1
   ```

3. The memory model uses the run's own provider key (`MODEL_API_KEY`
   or `meta_token`), through the metering proxy. The server's built-in
   embedding model downloads once into `SUPERMEMORY_MODEL_CACHE_DIR`
   (default `~/.supermemory/models`) on the first run.
4. Run `python3 tools/run_session_baselines.py --config configs/scenarios/all-supermemory.json`.

The server prints its own API key when it starts; memroi reads it from
that banner, keeps it in memory only and redacts it from the server
log.

## Hooks

A scenario config may reference a hook registry with `hooks_file`
(resolved like `provider_file`, read only from the scenario overlay).
Hooks are external subprocess commands (`shell=False`, `cwd` = repo
root, environment allowlist without provider secrets): one JSON payload
on stdin, one JSON decision object on stdout, per invocation.
The committed default `configs/hooks.json` is an empty registry, and
`examples/hooks/hooks.example.json` is a full example registry.
`hooks_file` may be set in any scenario config; no shipped scenario
config uses hooks.

Events, in probe order: `memory_recalled` (after recall, in the runner),
`session_start`, `pre_tool_call`, `post_tool_call` (only when the
simulator actually executed), `provider_error` (exactly once per failed
provider act), and `session_end` (once, idempotent). `pre_tool_call`
hooks may `allow` or `block`: a block is a synthetic reject
(`diagnostic_code="hook_blocked"`, or `"hook_error"` for a fail-closed
hook failure) delivered to the model as a `role=tool` observation; the
simulator is not called, so `seen`/`state`/`finished` stay untouched
and a blocked `finish` is not terminal. There is no parameter `modify`
and no `additional_context` injection — the parameters on the wire are
exactly what the model sent. All other events are observe-only.
Matching is glob (`fnmatchcase`) on the action name for the tool events.

Policy: 5 s timeout per call (registry ceiling 60 s), 64 KiB stdout cap,
`fail_closed=true` by default only for `pre_tool_call` (explicit `true`
on observe events is a load error; observe events always fail open).
The registry is validated before any provider call, must declare via
`script` every argv token that resolves to a local file under the
repository root, the registry directory or the cwd (absolute paths
outside those bases, e.g. system interpreters, are exempt and not
pinned), and its identity is pinned in the
manifest (`hooks_file_sha256`, per-entry `script_sha256`,
`hooks_enabled`); hook invocations are recorded in the trace
(`hook_events` plus per-step `hook_event_seqs`), and `metrics` gains a
`hook_events` block. The wire protocol stays v5: without `hooks_file`
nothing changes (no hook keys anywhere, bundles byte-identical), and
legacy v4/v5 bundles verify exactly as before. Hook scripts are trusted
operator code — no sandbox is promised. See
`examples/hooks/README.md` for the script contract and
`harness/hooks.py` for the dispatcher.

## Repository map

- `harness/session_action_baselines.py` — protocol, backends,
  simulator, scoring, metrics, bundles, verifier.
- `harness/{mem0_oss,ledgermind,reme,hindsight,cognee,claude_mem,honcho,graphiti,supermemory,langmem,letta,memobase}_backend.py` —
  the external memory arms (plus `*_server.py` helpers for the out-of-process arms).
- `harness/session_action_judge.py` — the semantic judge overlay.
- `harness/session_action_providers.py` — recording mock and live
  Chat Completions providers, budget guard, quota limiter.
- `tools/run_session_baselines.py` — the only runner.
- `harness/run_summary.py`, `tools/summarize_run.py` — cross-arm
  accuracy and cost summary of a finished run.
- `harness/bundle_audit.py`, `tools/audit_bundle.py` — scoring audit
  that replays a bundle and re-derives its score-bearing evaluations
  and metrics.
- `configs/provider.json` — the one model/provider preset;
  `configs/scenarios/*.json` — the fifteen canonical run configs
  (`mini.json`, `all.json`, `all-baselines.json`, `all-mem0.json`,
  `all-ledgermind.json`, `all-reme.json`, `all-hindsight.json`,
  `all-cognee.json`, `all-claude-mem.json`, `all-memobase.json`,
  `all-honcho.json`, `all-letta.json`, `all-supermemory.json`,
  `all-graphiti.json`, `all-langmem.json`)
  referencing it via `provider_file`;
  `configs/<arm>.json` — the external arms' sidecar templates.
  Launching
  is always `--config <one file>`.
- `data/`, `examples/` — real and synthetic fixtures.

## Limitations

- The real corpus is a development set, not held out; consent is
  documented by the author, without independent privacy review.
  `tools/heldout_commit.py` supports committing to a private held-out
  set; none is published yet.
- Gold labels were written by one reviewer. `tools/gold_review.py`
  produces a blind sheet for an independent second review; no second
  review is published yet.
- The judge defaults to the agent's own model. Its effect is bounded
  (upgrades only, literal score kept) and auditable with
  `tools/judge_audit.py`; publish its agreement with a human next to
  any judged result.
- Memory is recalled once per probe, with the probe goal as the query,
  before the action loop starts; the agent does not query memory again
  between actions.
- Plugins receive each message's real recorded time. mem0 OSS `add()`
  takes no timestamp, so the `mem0_oss` arm stores messages at ingest
  time.
- A single run is one sample; report `repeats` with pass^k for claims
  about reliability.
- Offline fixture results are self-tests, not model evaluations.
- No public leaderboard yet; governance for one is specified in
  `GOVERNANCE.md`, and deferred divisions (forgetting/privacy,
  scale/latency, black-box systems) are sketched in
  `docs/BENCHMARK_STANDARD_IDEAS.md`.
- `total_usd` is agent-side cost; memory-side service cost is not
  claimed for the built-in local backends.

## Author & disclosure

Stanislav — owner of the project. The author also maintains
LedgerMind, whose benchmark action-task protocol this harness
reimplements compatibly; this conflict of interest is disclosed in
`GOVERNANCE.md`. Every system, including the author's, is measured
under identical rules.

## Licensing

Code Apache-2.0; docs and the real corpus CC BY 4.0; synthetic
example CC0 1.0. See `LICENSING.md` and `THIRD_PARTY_NOTICES.md`.

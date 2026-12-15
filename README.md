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
  Codex hooks, local worker, local Chroma, and read-only stdio MCP search
  tools (`search`, `timeline`, `get_observations`, `dumb_search`,
  `get_tool_uses`) backed by `scripts/mcp-server.cjs`, one install per
  scenario; the replay is paced to the observer's queue, its retry with
  reasoning disabled goes out as built, auto-update is off
  (`configs/claude_mem.json`, [docs/CLAUDE_MEM.md](docs/CLAUDE_MEM.md)).
- `memobase` — Memobase self-hosted (the developer's own docker stack:
  pinned `ghcr.io/memodb-io/memobase:0.0.42`, `pgvector/pgvector:pg17`,
  `redis:7.4`) driven by the official SDK (`pip install '.[memobase]'`,
  pinned `memobase==0.0.27`): each history record goes in as a
  `ChatBlob` with its real message times and is never retried. After each
  insert and after the stage's own `flush`, the buffer is checked for
  `failed` and `processing` entries; any of them fails the family. The
  probe asks `user.context()` at its shipped default of 1000 tokens with
  the task's query as its one chat message (event search, as the
  upstream MCP search does: `memodb-io/memobase`, `src/mcp/src/main.py`,
  checked 2026-12-12). The memory route raises a request's `max_tokens`
  below 256 to 256, which in practice only the vendor's startup check
  sends; the deviations are listed in the manifest (config:
  `configs/memobase.json`). Memobase Cloud is never used.
- `honcho` — Honcho's Codex plugin (`@honcho-ai/codex-honcho`) against a
  self-hosted Honcho server (API, deriver, Postgres with pgvector, Redis)
  in Docker, pinned images; no Honcho cloud (`configs/honcho.json`). The
  plugin's `SessionStart` snapshot (`<honcho-memory>`) is injected at
  probe start, and the agent gets Honcho's read-only API tools
  (`honcho_search`, `honcho_get_peer_context`, `honcho_chat`) per probe.
  Embeddings are truncated to 1536 dimensions, and the proxy
  hop waits the provider's 300 s. The deviations are declared in
  `HONCHO_DEVIATIONS` (`harness/honcho_backend.py`) and in the run manifest.
- `letta` — Letta Code on its local backend: `letta dream` over the
  history at each probe checkpoint, the probe gets the dreamed agent's
  core memory as Letta Code compiles it (the `<available_skills>` list is not
  injected) plus read-only MemFS tools over its committed git tree
  (`memfs_list`, `memfs_grep`, `memfs_read`), pinned image (`configs/letta.json`). The dream container also
  mounts the vendor's `agent-trajectory` 0.5.0 Python package read-only (sha256
  pinned in `configs/letta.json`) on `PYTHONPATH`; whether the dream uses it is
  the dream's own choice.
- `supermemory` — Supermemory Local (`supermemory-server` 0.0.9, pinned
  by version and sha256) with the official `codex-supermemory` plugin
  (1.2.1, pinned hook digests) talking to it over local REST v5: the
  plugin's own Stop hook saves each turn, `SessionStart` and
  `UserPromptSubmit` (`recall.js`) auto-inject profile + clipped previews,
  and the agent gets read-only `search_memory` (`POST /ns/{containerTag}/search`,
  unclipped hybrid results). The stage window holds until
  1800 s after the stage's last Stop and then reads the family's session
  document (a read that does not answer is retried for at most 120 s after
  the window's end, plus one read timeout; a document still processing then
  is counted as unfinished, not failed; see the stage rules below), and each
  probe reads the
  plugin's SessionStart profile and UserPromptSubmit recall in a fresh
  session (`configs/supermemory.json`). The server's memory model is the
  run's model through the metering proxy, with `memory_reasoning_effort`;
  embeddings are the server's built-in local model. No cloud service is
  used.
- `graphiti` — Graphiti (graphiti-core 0.32.0) on FalkorDB, one episode
  per round and read-only MCP search tools (`search_memory_facts`,
  `search_nodes`, no pre-action auto-injection)
  (`pip install '.[graphiti]'`, `configs/graphiti.json`,
  [docs/GRAPHITI.md](docs/GRAPHITI.md)).
- `langmem` — LangChain LangMem in-process (`pip install '.[langmem]'`,
  pinned `langmem==0.0.30` and `openai==2.6.1`): the background memory manager
  (`create_memory_store_manager`, background-quickstart wiring: fixed
  `("memories",)` namespace, every other factory argument at its shipped
  default) reads each finished turn into an indexed `InMemoryStore`, and
  the probe injects the `store.search` hits (shipped default limit 10;
  the scenario `top_k=8` is not applied) (`configs/langmem.json`). Its LLM
  and embedding calls go through their own `/langmem/` gateway route, which
  meters them and sets the run's `memory_reasoning_effort` on every chat
  call. The route changes two requests and, when a request has no
  `prompt_cache_key`, adds a run-scoped one (the gateway's mechanism for every
  gateway route); all are declared in the manifest and flagged per row in the
  ledger: a forced `tool_choice` is sent as `auto`
  (live probe on 2026-12-13: the upstream muse-ember-1.1 at
  https://api.meta.ai/v1 answered HTTP 400 to `required`, and its error says
  only `auto` is supported; a named `tool_choice` was not tested;
  `tool_choice_rewritten`), and `encoding_format` `base64` is sent as `float`
  (the local embedder accepts only `float`). A forced tool call sent as `auto`
  can come back as text; it is re-asked with the same request, up to two
  times; each re-ask is one metered generation (`required_tool_call_reasked`;
  every reply without the call counts in `required_tool_call_missing`).
  429 and 500/502/503/504 answers are retried on the LLM leg only, on the
  shared benchmark quota, not as product behaviour (429 up to 6 retries;
  overload up to 5 retries on exponential pauses from a 2 s base —
  2, 4, 8, 16, 32 s — honouring a valid `Retry-After`, capped at 60 s).
  The chat client keeps the
  openai SDK's default retries (`max_retries` is not overridden; the SDK
  retries twice): each attempt is one request through the route and one
  ledger row. A generation is one chat-model call, so `llm_extra_attempts`
  (the route's LLM ledger rows minus the arm's generations) counts the
  attempts beyond one per generation; it changes no flag. The embedding leg's
  SDK retries are not counted. The route gives up min(30 s, a quarter of the
  client's timeout) before the client's timeout, so the client never abandons
  a request the route still holds. An upstream answer that arrives after the route's
  deadline is not read, and its usage is not ledgered; the route writes that
  request as a row with `upstream_status` 0 and no usage. Such rows (the
  route's own timeout, a connection failure, or a deadline reached before the
  request was sent) are counted in
  `route_unanswered_calls` and, as every failed LLM call of every route, in
  `extraction_upstream_failures`. A forwarded terminal such row — the request
  was sent upstream and no answer came back, marked `upstream_unanswered` in
  the ledger — also counts in `extraction_unanswered_calls` (the runner's
  per-arm delta of the proxy counter over memory routes; the `/runner/`
  agent leg is excluded, since `cost_complete` is about memory cost) and
  makes the arm's cost incomplete (`cost_complete=false` in the summary): the
  provider may have charged for it, so the recorded cost is a lower bound.
  Rows the route itself refused (`rejected_auth`/`rejected_stream`) and
  deadline-before-send rows count in neither, and absorbed 429/overload
  retries are pending rows that never carry status 0. Bundles without the
  metric fall back to scanning the arm's own proxy ledger; with no
  attributable ledger the count is unknown (`null`), not clean. A retry by
  the SDK after such a row is a new request: its answer is metered, the
  abandoned request's cost is not recorded — and this holds for every route,
  not only LangMem: a forwarded terminal status-0 row on any memory route
  flips that arm's `cost_complete` the same way.
  Failure rule: a generation that raises, and a failed store write, fail the
  round and the family unless the failure is recovered. A failure in
  trustcall's `extract_updates` node is recovered by a later success in that
  node: trustcall runs that node again after an error, with a "Fix the validation
  error" message (`_ExtractUpdates.invoke`, `trustcall/_base.py:1016-1030`;
  `validate_or_retry` routes the turn back, `:343-351`), so that success is a
  retry of the same task. An exception in trustcall's `extract` node leaves the
  turn: the
  harness runs the turn again only for transient errors (`_is_transient`), up
  to `manager_max_retries` re-runs (`LangMemBackend._process`); the shipped
  `configs/langmem.json` sets that to 0, so no turn is re-run and the round
  fails. A failure in trustcall's `patch` node is not recovered: `_Patch.invoke`
  swallows the exception and ends the branch (`trustcall/_base.py:1096-1101`),
  so the fixable call is lost. A failed store write of the completed try fails
  the round; one from an earlier try is superseded when the turn runs again and
  completes (`store_put_failures` still counts it).
  A generation the arm's call budget refuses sends no request: it is a failed
  generation of its node that no later generation settles, and the round fails
  with `BudgetExceeded` (the probe's status is `budget_exceeded`). It is counted
  in `budget_refused_generations` and in `unrecovered_generation_failures`, not
  in `failed_generations`, since no call was made.
  Invalid tool calls: trustcall repairs a validation error in its patch node
  with `PatchFunctionErrors` (bound under a forced choice,
  `trustcall/_base.py:1050`; applied at `:1458`). The re-asks cover that node.
  If the provider answers it with text, nothing is patched, and trustcall reads
  `tool_call_id` from a state that lacks it (`trustcall/_base.py:1106`:
  AttributeError; ExtractionState has no tool_call_id). That AttributeError occurs
  only when a patch-node answer carries no tool call, which a provider that
  honours `required` does not return. The round fails, and its message counts
  the forced calls still missing after the re-asks (`required_tool_call_unrecovered`).
  Counters: `failed_generations` (every failure), `recovered_generation_failures`,
  `unrecovered_generation_failures`, `store_put_failures`. Counted, not failed:
  `length_truncations`, `empty_responses`, `empty_extractions`, and
  `trustcall_drop_warnings`, which counts WARNING/ERROR records on trustcall's
  `extraction` logger (one lost tool call can log several records), not
  dropped tool calls.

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
judge aggregate, token total, `fields_total`, `termination_reasons` list
or data digest does not re-derive, and never calls a provider. `costs.cost_usd` is not re-derived: the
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

Comparative pricing does not use that factual bill. The provider cache
is content-addressed within one account, so a per-run `prompt_cache_key`
(declared at run level in the manifest `gateway_prompt_cache_key` block,
recorded per ledger row) does not isolate runs from it — a key can be
present in every request while a first extraction call still comes back
almost entirely cached. `summarize_run` (summary v4) therefore re-prices
each arm automatically and cache-independently at summary time: the agent
leg by `simulate_agent_bundle` over the bundle's recorded calls (empty
cache per run × arm × leg × model scope), the memory leg by
`simulate_memory_chains` over the metering-proxy hash chains, into
`total_simulated_usd` (`memory_cache_cost` carries `simulated_usd`,
`no_cache_usd`, `actual_usd`, `complete`, `reason`; `total_simulated_reason`
says why it is unavailable). The booked provider cost (`cost_usd`,
`memory_cost_usd`) and cache-hit statistics (`memory_cache`,
`memory_cache_warm`) are disclosed in the same rows. A warm cache, or
`cost_complete: false` from the provider's own metering (for example a
missing `metering_complete`), does not by itself block comparison on a
complete simulated price — but the table's `comparable` flag still
requires `cost_complete`, no broken probes and no warm cache, and the
runner's budget guard still settles on the factual provider bill. See
`docs/EVALUATION_INTEGRITY.md`, "Automatic cache-independent comparative
pricing".

A probe whose trace ended on `memory_error` or `provider_error` is
broken, not a memory failure: the runner replaced its trace with an empty
one because the memory or the provider failed. A probe that the benchmark's
own budget guard stopped (`budget_exceeded`) is broken too. The summary
counts broken probes apart (`probes_broken`, by reason, and their ids in
`probes_broken_ids` where they pair with the probes). They stay in the
accuracy denominators as fails, and the field denominator counts every
probe's rubric fields, empty traces included (`fields_total`). An arm with
a broken probe is marked `b` and is not `comparable`, and neither is any
comparison with it, including a broken `raw_history`; the table's `*` marks
such comparisons and its legend names the causes. Rerun the broken families.
Metrics written by code before commit 3978ea9 (2026-12-08) have no
`termination_reasons`: their broken count is unknown, marked `?`, not zero.
Metrics without `fields_total` count fields from `field_statuses`, which
leaves out the fields of empty traces (if there are any); such arms are
marked `l`. Deleting `fields_total` is not blocked: the bundle is accepted,
with a `warn:` line when empty traces leave fields out. The audit prints these
findings as `warn:` lines and does not fail a bundle for broken probes, which
stay valid evidence. It checks that `termination_reasons` matches the probe
rows in order, and that a protocol v5+ bundle has the list, so an edit to that
list fails it unless the rest of the bundle is rewritten to match. The audit
checks consistency, not provenance: a bundle rewritten consistently in every
file (for example, to protocol v4) passes with a legacy warning, and catching
that needs an external anchor, such as published bundle digests.
`context_overflow` is not broken: the injected memory did not fit the context,
which is a memory failure. See `docs/EVALUATION_INTEGRITY.md`, section 6.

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
values); the manifest records `same_model_as_agent`, and summaries report
judged field accuracy (`fields_correct / fields_total`) as the sole headline
accuracy metric (literal matching acts only as a pre-filter before the judge). Set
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

One server serves every family of the arm, and the families run in
parallel. Two of the server's own knobs are set for that case:
`server.ingest_concurrency` = 12 (`SUPERMEMORY_INGEST_CONCURRENCY`,
vendor default 2) and `server.embedding_ram_limit` = `"2gb"`
(`SUPERMEMORY_EMBEDDING_RAM_LIMIT`, vendor default `1gb`). The vendor
defaults are sized for one user; 12 independent families share this
server, and a server per family does not fit the machine's RAM. The
server's own startup log names `SUPERMEMORY_EMBEDDING_RAM_LIMIT` as the
setting to change. A key that is absent from the config sets nothing,
so the vendor default applies. The ingest slot timeout
(`SUPERMEMORY_INGEST_SLOT_TIMEOUT_MS`, 45 min), the embedding pool and
the embedding model keep their vendor defaults. The run manifest
records the set values, the vendor defaults and the reason.

Stage rules. Each Codex turn fires one Stop, a single POST with the
plugin's own 25 s timeout and no retry inside the plugin. The plugin
moves its cursor only when the server accepts the POST, so an unsaved
delta is resent by the next Stop. At the end of a stage one extra Stop
of the same turn is sent only when the last Stop left its delta unsaved;
it stands in for the user's next Stop. The plugin's flush.js always exits
0 and swallows its own exceptions, so a plugin failure shows up as a POST
that was not saved (the cursor did not move); the next Stop resends it (at
the stage's end, the extra Stop does), and the family fails only if the rows
stay unsaved after the extra Stop. The harness keeps a safety net of its own:
a hook process that exits non-zero, times out or prints output that is not a
JSON object fails the family at once, whatever the cursor did. An empty delta
(everything was `<private>`) is
normal. Supermemory 0.0.9 exposes no completion signal for its memory
agent (no `dreamingStatus` in the v5 GET; `status=done` precedes the
memory agent), so each stage is probed a fixed `stage_deadline_s`
(1800 s) after its last Stop: the window polls the session document
every `poll_interval_s` and holds to its end (`barrier_timeout_s` caps
it), whatever the status says. Each poll first checks that the server
process is alive; a dead process fails the family at once. A read that
fails with the server alive (timeout, connection error, 5xx, unreadable
body or no `system.status`) is counted in `status_poll_failures` and the next
poll reads again; inside the window such failures never fail the family. An
empty `system.status` is unreadable too: the plugin accepts only its listed
statuses (codex-supermemory 1.2.1, `dist/hooks/flush.js` ~6817), and none is
empty. The end-of-window read must answer: it is retried every poll for at
most 120 s (`FINAL_READ_GRACE_S`) after the window's end, and if no read
answers within that time with the server alive, the family fails. The last
attempt may wait one read timeout (`status_timeout_s`, 30 s by default) for its
answer, so the barrier ends at the latest 120 s plus one read timeout after the
window's end.
The probe's UserPromptSubmit has a 75 s
harness timeout, above the plugin's own 60 s recall timeout. The recall
block ends with a hint naming the plugin's `search_memory` tool, which
the harness exposes as a read-only agent tool backed by Supermemory
Local REST v5 (`POST /ns/{containerTag}/search`, `searchMode="hybrid"`,
unclipped results, capped at 8 calls per probe).

Each stage row and the arm totals count `documents_done` (status `done`
in the end-of-window read), `documents_failed` (`failed`) and
`documents_unfinished` (any other status): one outcome per stage. The
`capture_missing` counter counts every Stop whose delta was not
delivered, including a delta that the next Stop recovered. A document's
product result (done, failed or unfinished) is not an error: the probe
reads whatever memory exists. A family fails at once on a harness error:
a dead server process, a refused status (401/403), a document missing
after a saved Stop (404), any other answer outside 2xx and 5xx (a 4xx, or a
redirect the client did not follow), or a hook process that exits non-zero or
times out. The end-of-window read also fails the family when no
read answers within 120 s plus one read timeout with the server alive. A status
read that fails with the server
alive is counted in `status_poll_failures` (also in the arm totals) and the
next poll reads again; inside the window such failures never fail the family.
A POST that stays unsaved after the extra Stop also fails the family.

### Full-cycle run (all arms)

`tools/run_cycle.py` runs one complete live cycle of the benchmark:
the 13 per-arm invocations (15 arms, baselines suite first) in
`VALID_ARMS` order, sequentially, with a $3.0 budget cap per invocation
(effective configs are generated by the driver into the cycle work dir;
shipped configs are never modified). After every invocation it applies
gates G1–G7 (runner exit code, expected bundle count, `audit_bundle`,
manifest protocol version, complete metrics — 0 broken probes, 24
probes, 110 fields — complete cost or complete simulated price under
`harness.run_summary` logic, with factual `cost_complete` disclosed in
state — and digest publish/verify) and stops the whole chain at the first
failed gate. A low score is not a gate failure.

The Graphiti arm needs FalkorDB, which the driver does not start; bring
it up first with the documented command
(`docker run -d --name memroi-falkordb -p 6379:6379 falkordb/falkordb:v4.24.0@sha256:d5352cbd4059f7fe38cf04c431f5507510e22f4bde8057675ede323c6a96d7ec`,
see `docs/GRAPHITI.md`). The local reranker/embedding services are only
TCP-probed by preflight, never restarted.

```bash
python3 tools/run_cycle.py --dry-run        # print the plan, create nothing
python3 tools/run_cycle.py --preflight-only # paid-call-free readiness check
python3 tools/run_cycle.py                  # fresh full cycle (label cycle3-v9)
python3 tools/run_cycle.py --resume         # continue from the cycle state
```

State (per-step status, bundles, logs, generated configs) lives in
`<runs-root>/_cycle-<label>-state/` (`--runs-root` defaults to the
sibling `memroi-runs` directory; `--cycle-label` selects another label,
e.g. `cycle4-v9`). An existing `out_dir` is never overwritten: preflight
fails while one is present without a covering state record, and a fresh
start without `--resume` refuses an existing state file. `--resume`
skips steps already complete (after re-verifying their bundles and
digests), retries only the digest stage of a step that failed solely at
G7, and refuses steps that failed earlier gates or were interrupted —
those need a new `--cycle-label`. Ctrl-C marks the running step
`interrupted` and exits 130; nothing further is launched.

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
- `tools/run_cycle.py` — production driver for one full live cycle
  (13 invocations / 15 arms, $3 cap each, gates G1–G7, state + resume;
  see "Full-cycle run" above).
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

## Verification and reproduction

Every published number can be checked from public files, without trusting
the maintainer. Published runs live in a public Hugging Face dataset
(linked from the leaderboard), one dataset tag per leaderboard release:
`runs/protocol-v<N>/` holds the arm bundles exactly as the runner wrote
them, `traces/` holds each run's full work directories as `.tar.zst`
archives, and `leaderboard/` holds the table the leaderboard shows. The
SHA-256 digests of every bundle are committed here, in
`docs/bundle-digests.json`, and of every trace archive in `SHA256SUMS`, so
a file changed in the dataset no longer matches this repository.

Check one arm (no keys, no network calls besides the download):

```bash
pip install -U huggingface_hub
DATASET="<owner>/memroi-runs"  # as linked from the leaderboard
TAG="<release tag>"           # e.g. v9-season1
hf download "$DATASET" --repo-type dataset --revision "$TAG" \
  --include "runs/protocol-v9/session-actions-all-mem0-*/**" \
  --local-dir memroi-runs

# 1. The files are the ones that were published.
python3 tools/bundle_digest.py verify memroi-runs/runs/protocol-v9/<out_dir>/<run>/<arm>
# 2. The score follows from the evidence: replays every probe and re-scores it.
python3 tools/audit_bundle.py memroi-runs/runs/protocol-v9/<out_dir>/<run>/<arm> \
  --data-dir data/memory-lifecycle-2026-11-22 --verify-digest
# 3. What the memory injected and what the agent answered, per probe.
jq -c '{probe_id, status, statuses: .evaluation.field_statuses}' \
  memroi-runs/runs/protocol-v9/<out_dir>/<run>/<arm>/probes.jsonl
```

Each row of `probes.jsonl` carries the full `conversation` (the memory
injection sits inside `action_history`), the agent's `steps`, and the
`evaluation` with `recorded_values`, `field_statuses` and judge verdicts.
`calls.jsonl` holds every agent call with its token usage.

To reproduce an arm, install its product as `configs/<arm>.json` pins it,
supply your own provider key, and run its scenario config:

```bash
python tools/run_session_baselines.py --config configs/scenarios/all-<arm>.json
python tools/summarize_run.py <out_dir>/<run>
```

or the whole cycle with `tools/run_cycle.py` (see "Full-cycle run").
Compare your `summary.json` with the published one. One run is one
sample: the leaderboard averages several runs per arm, so compare against
the spread of published runs, not one number.

If something does not match or looks wrong, open an issue with the
matching form (arm setup bug, harness bug, scoring or rubric dispute,
bias report); `CONTRIBUTING.md` says how fixes are made and how the
leaderboard is updated. A reproduction by someone other than the
maintainer moves an arm from Silver to Gold (`GOVERNANCE.md`).

## Limitations

- The real corpus is a development set, not held out; consent is
  documented by the author, without independent privacy review.
  `tools/heldout_commit.py` supports committing to a private held-out
  set; none is published yet.
- Gold labels were written by one reviewer. `tools/gold_review.py`
  produces a blind sheet for an independent second review; no second
  review is published yet.
- The judge defaults to the agent's own model. Its effect is bounded
  (upgrades only, literal matching used strictly as a pre-filter) and
  auditable with `tools/judge_audit.py`; publish its agreement with a human
  next to any judged result.
- Active auto-inject arms (`mem0_oss`, `ledgermind`, `reme`, `hindsight`,
  `cognee`, `memobase`, `langmem`) recall once per probe before the action
  loop (`memory_tools=None`); tool-backed arms (`claude_mem`, `graphiti`,
  `letta`, `honcho`, `supermemory`) also expose their product's read-only
  search/inspection tools during the probe (up to 8 extra calls per probe,
  billed to the agent's budget without consuming task `max_actions`).
- Plugins receive each message's real recorded time, except families
  declared on logical clocks in the run manifest (`timestamp_clock`),
  whose recorded times are implausible as conversation times and reach
  no arm. mem0 OSS `add()` takes no timestamp, so the `mem0_oss` arm
  stores messages at ingest time.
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

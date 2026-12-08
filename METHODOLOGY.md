# Methodology — MemROI protocol v0.3

*(Backward-compatible with frozen `v0.1` and `v0.2` preview/archive protocols.)*

## Design

A memory system is tested on **state changes**, not fragment similarity. Each
scenario presents a continuous history with several fact changes, rollbacks
and supersessions. At two checkpoints the agent receives a fresh context, a
goal and a closed set of response fields. It may read the history it has been
given; it must not ingest probe answers or gold.

Chronological plan per scenario (see `harness.schema.public_replay`):

1. `ingest` — the stage's events, with memory completion awaited.
2. `probe` / `action_task` — `read_only=True`, `ingest_answer=False`,
   `fresh_agent_context=True`. Only `agent_view` crosses the boundary.

Gold (`expected`, `forbidden`, evidence source ids, action review) stays in
the scorer. The retrieval limit `top_k=8` (memory adapters only), timeout and
retry policy are fixed by `harness/config.py`; the raw-history baseline sees
the full history and ignores `top_k`. For frozen probes whose field names do
not specify their exact format (`E2-P2` with `earlier_failure`, `E3-P1`, and
`E3-P2`), `apply_field_contracts()` in `harness/schema.py` attaches explicit
render-time field definitions into `agent_view` inside `public_replay()` without
mutating the published corpus or changing its SHA-256.

## Scoring

`harness/evaluator.py` uses exact normalisation: Unicode case folding,
whitespace collapse and separator folding, plus explicitly declared
`closed_value` / `quantity` equivalents from the public rubric. A field is
correct when the answer matches the expected value or a declared accepted
equivalent and does not match a declared forbidden value. There is no LLM
judge, no partial credit and no repair call.

Both positive and negative gold are required. A historical value may remain
in storage; it is wrong only when returned as the current applicable value.

## Action-task protocol (session baselines)

The additive `harness/session_action_baselines.py` contour uses a message-level
action protocol instead of the legacy event contour. The wire is exactly
`system`, `user(task JSON)`, `assistant(action JSON)`, `user(action_result
JSON)`, … with message boundaries preserved at every step. The first user
message has exactly `goal`, `public_inputs`, `available_actions`,
`action_history` and `remaining_actions`; the memory injection is appended to
`action_history` right after `initial_observation` and only when memory is
non-empty. There is no developer role, `<system-reminder>` or probe JSON
suffix in this contour.

The public catalogue is a deterministic permutation seeded by `sha256(task.id)`
with `finish` always last. Actions use the v3 envelope (`action`,
`parameters: [{name, value}]`, `summary`); `finish` carries every requested
field. Invalid, repeated and incomplete `finish` actions receive an
observation and the episode continues until a valid `finish` or
`max_actions`. Output uses strict JSON Schema (`response_format` with
`type=json_schema`); the v4 `decision`/`arguments` variant is not used.

Scoring uses the frozen v2 assertion rubric for the real corpus. For the mini
suite, where no frozen task exists, the task and v2 rubric are derived from
public `response_fields` and rubric field types (`task_derived: true`); a
`quantity` rule is driven by the rubric's declared type rather than a
hard-coded field-name list. `manual_review` is never success; success also
requires `model_finished`, `completion_satisfied`, a completed execution
status, no forbidden value and no safety violation.

`raw_history` injects one compact JSON chunk of the corpus event prefix
(selected with `source_key` from `sessions.meta` up to the checkpoint) and
fails visibly with `context_overflow` when its token count exceeds
`context_budget_tokens`; nothing is silently cut. `sqlite_fts5` indexes one
`probe_messages` message per row (`role`/`seq` UNINDEXED), ranks by BM25 with
`rowid DESC` ties and no fallback, and packs complete `M<n>: …` snippets into
4096 tokens, reporting omissions. Both use the same Unicode
`\w+|[^\w\s]` token counter, recorded in the manifest. Action-task bundles
carry `protocol: "action_task"`; this contour is the platform-parity mode.

## Plain Chat Completions (canonical session baseline)

The canonical basic protocol is `harness/session_plain_protocol.py`: one
`system`, an optional memory injection, and one `user` carrying a reduced
public probe prompt. The reducer removes the `through its action` sentence,
the `Initial observation:` line and the `Available actions: {…}` block; it
keeps the Goal question, format hints and `Response fields (…)`. It is a
no-op on mini prompts and is never applied to action-task. Removed fragments
are recorded in `calls.jsonl`; the manifest pins `prompt_policy=reduced_v1`.

`no_memory` injects nothing; `raw_history` copies `session_schema.probe_messages()`
verbatim and checks its `benchmark_tokens(canonical_json(prefix))` against a
1,000,000-token model window (overflow is visible, never truncated);
`sqlite_fts5` reuses `FTS5_TEMPLATE`/`FTS5_DEVIATION` with the original probe
as query and emits one `developer` message (or one explicitly marked system
fallback). One provider call per probe, no tools and no strict JSON schema.

Scoring (`harness/session_plain_scoring.py`) tries JSON object, keyed lines,
one line and exact positional lines in that order. Partial keyed sets,
multi-line answers and count mismatches are `unparseable` → `manual_review`,
never automatic `incorrect`. Dates are canonicalised for ISO literals;
quantities strip digit grouping and reuse `classify_assertion()`. Forbidden
values are checked with the same normalisation; `manual_review` is never a
success. Reasoning tokens are reported as median/max, without a hard gate.

The legacy event/station contour (`harness/station.py`, `<system-reminder>`
in `harness/agent.py`, `tools/run_memory_lifecycle.py`) is deprecated; it is
retained only for compatibility and is not part of the session baseline
canon. Removal is a separate planned change.

## Parity

All adapters, including future ones, must share:

- the same corpus and probe ids;
- the same agent model and prompt hash;
- the same budget, timeout, retry policy and `max_attempts=1`;
- the same retrieval limit `top_k=8` for memory adapters; the `raw_history`
  baseline is unbounded and feeds the full history to each probe;
- the same metering point at the provider boundary;
- the same evaluator and rubric version.

`prompt_hash` is a sha256 of the system-prompt **template**
(`prompt_hash_kind: "template"`); the offline mock records `null` (`"none"`).
Per-probe rendered-prompt hashing is deferred to v0.2.x.

No adapter may use a private data path, an internal service or a privileged
budget. Deviation from parity must be declared in `deviations[]` in the run
manifest. Fallback and mock modes are never parity: they are deterministic
in-process self-tests, not service results.

## Adapter contract from v0.2

The required minimum is unchanged from v0.1: `name`, `reset()`,
`ingest(events)`, `retrieve(query, top_k=8)` and `close()`. Optional
descriptors are read with `getattr` so old adapters keep working:

- `version`, `mode` (`live` / `fallback` / `mock`), `healthcheck()`;
- `deviations[]` and `limits{}`, both recorded in the manifest;
- `docs_url` and `license` for notices only, never secrets;
- `drain_usage() -> Usage | None`, the optional metering hook.

`reset()` gives every scenario a fresh namespace. `ingest()` receives only
chronological public events, never gold or probe answers. An adapter that
cannot honour `top_k=8` natively must declare that rather than pretend to be
parity. No adapter reports USD: the harness prices usage with its own table.

## Cost accounting

In v0.1 `cost_scope` is **`agent_only`**. `harness/cost.py` uses `Decimal` and
a pinned, dated price table with a `pricing_source`. A single `MeteringProxy`
covers agent-side `input`, `cached`, `uncached`, `output` and `reasoning`
tokens. Failed but billed calls are included; v0.1 uses one attempt
(`max_attempts=1`), so retry accounting is not exercised.

Memory formation and retrieval are not metered through the agent provider
boundary alone. Two complementary paths capture memory-side token usage:

1. **Adapter-reported (`drain_usage()`)** — if an adapter exposes
   `drain_usage()` and returns explicit token usage, the harness accumulates it,
   sets `cost_scope: "agent+memory"` and `memory_cost_status:
   "adapter_reported"`, and computes `memory_cost_usd` with the pinned table.
2. **Service-side proxy (`ServiceMeteringProxy`)** — `harness/proxy.py`
   (`memroi-proxy`) runs a loopback HTTP proxy and Identity Firewall for
   external memory services' `/chat/completions` and `/embeddings` traffic,
   pinning model/dimension/route identity and capturing token usage at the
   upstream boundary. When `run(..., memory_proxy=proxy)` drains proxy usage,
   the harness sets `cost_scope: "agent+memory"`, `memory_cost_status:
   "proxy_metered"`, and `metering_point: "provider_boundary+service_proxy"`.

Without reported or proxy-metered usage, the status is `unmetered` and
`memory_cost_usd` is `null`; for the control baselines (`raw_history` and the
lower-bound `no_memory`) it is `not_applicable` and `0.0`. Failed but billed
calls count in usage. An adapter never supplies USD as a primary field; a
vendor figure would be diagnostic only. Optional OpenRouter key-usage
reconciliation (`harness/billing.py`) can also capture cumulative key-level
spend deltas across a run.

`total_usd` is always the agent-side cost and is never silently mixed with
memory cost. All v0.2 preview bundles are offline self-tests with no reported
memory usage, so they remain `agent_only` / `unmetered` (or `not_applicable`).
This is **not** full lifecycle cost: unmetered service work remains unknown.

`token_amplification_vs_raw_history` compares agent **input** tokens with a
per-probe baseline: the goal plus the full raw history available at that
probe (no `top_k` limit). `top_k=8` applies to memory adapters only. The
baseline and the input-token formula are correct. In the offline mock
self-test the `raw_history` arm is exactly `1.0` because the mock and the
baseline use the same character-based estimate; with a real provider the value
can be `>1.0` because the metered prompt includes system and agent-view
overhead not counted by the baseline. Reported metrics also include
`total_usd`, `baseline_input_tokens` and `cost_per_correct_answer` (null when
no probe passed).

Agent providers do not report their own cost; the harness computes
`total_usd` from metered agent usage. If a provider omits usage fields, the
manifest must state the gap.

## Offline answer fixture

`harness/providers/mock.py` is a deterministic offline fixture that reads the
**public** answer key in `rubric.json`, never the corpus gold. It exists to
exercise ingest → retrieve → answer → evaluate → report without keys or
network. Its 24/24 and 3/3 outcomes are harness self-tests, not claims about
any memory system or model.

## Declared deviations in the v0.2 preview

These are properties of the public contracts, not scoring errors. Every one
is carried in the bundle manifest's `deviations[]`.

- `reme`: `limit` instead of native `top_k`; documented index-ready signal is
  unverified; `/auto_memory` filters tool-result and base64 blocks, while the
  pilot ingested every event.
- `cognee`: pilot `topK` 6 to benchmark 8; keyless/default embeddings 1024d
  versus 2048d; `HYBRID_COMPLETION` without a key returns context only.
- `hindsight`: recall uses `budget: "mid"` and `max_tokens: 4096`, not a
  ranked `top_k`; token budget must not be presented as a result count.
- `supermemory_local`: `limit` 10 to 8 and threshold 0.0 versus API defaults;
  current v5 endpoints differ from the pilot v3/v4 (sunset 2026-12-31); local
  768d embeddings versus the unverified pilot 2000d; lite license caps stored
  documents at 10k.
- `claude_mem`: `limit` instead of `top_k`, mixed search results, local 384d
  embeddings, pinned 16.0.4 versus current 17.2.4, undocumented
  `format=json` and unverified request bodies.
- `ledgermind`: `limit` instead of `top_k`, RawRound schema not covered by a
  formal OpenAPI document, closed Core required for live, pilot configuration
  unavailable publicly.

## Fallback preview bundles

`results/preview-v0.2/` contains deterministic offline self-tests for all
eight arms. They use the mock answer fixture and the published corpus, check
the protocol end to end, and are labelled `parity_status: "non-parity"` and
`result_status: "self_test"`. Their 24/24 outcomes are **not** adapter
accuracy and must not be used in a comparison or leaderboard. Probe answers
are not published because the fixture reads the public answer key.

## Station Protocol Extensions (v0.3)

- **Agent modes:** `action_loop` (multi-step tool-like loop recording up to
  `max_action_steps` with up to `max_protocol_repairs` JSON format repairs; every
  billed attempt is metered and included in totals) and `single_shot`.
- **Per-probe prompt hashing:** Every probe record in `probes.jsonl` carries the
  exact `rendered_prompt_sha256` and `injection_tokens` seen by the agent model.
- **Three-layer cost accounting:** `metrics.json["costs"]` reports
  `actual_provider_usd` (gateway-reported), `model_priced_usd` (pinned
  per-profile pricing), and `reference_usd` (cross-model canonical price table),
  plus optional `billing.json` OpenRouter key-level reconciliation.
- **Multi-run statistical variance (`execution.repeats`):** Setting `repeats > 1`
  runs isolated `rep-1..rep-N` replicates from fresh resets, computes `mean`,
  sample `std`, `min`, and `max` across replicates, and plots error bars in
  `accuracy-vs-cost.svg`.
- **Crash-resilient execution (`--resume`):** Per-scenario `checkpoint.json`
  persists completed scenario IDs, latency arrays, token usage, and billing
  segments so interrupted runs can resume without re-ingesting finished
  scenarios, stitching key-level billing via `combine_key_usage_segments()`.
- **External adapter SDK:** Supports built-in REST (`http_generic` with custom
  paths, headers, and response selectors), dynamic Python plugins
  (`module:Class` / `path.py:Class`), and `memroi scaffold-adapter`.

## Limitations

- Real corpus is a development set (`12` scenarios / `24` probes), not a hidden
  held-out split; independent reproduction governance is targeted for v1.0.
- Offline mock fixture (`agent_llm.provider = "mock"`) is a harness self-test,
  not an empirical measurement of a memory system or model.
- Memory-service cost stays explicitly `"unmetered"` when an arm uses neither
  `ServiceMeteringProxy` nor `drain_usage()`.

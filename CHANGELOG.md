# Changelog

## Unreleased

- **ReMe and Cognee keep their plugin's shipped instruction; LedgerMind
  retries as shipped:** the ReMe arm now injects the plugin's
  `<reme-guidance>` block and its untrusted-context lead line with the
  recalled items, and the Cognee arm injects the lookup's status line,
  memory header and credit instruction plus every section header, entry
  tag and `[dataset <name>]` mark, as real Codex does. Before, both arms cut
  that text, while Hindsight and LedgerMind already passed theirs. The
  preamble rides as the first chunk and is not counted as a hit
  (`returned_count` stays the hit count). The LedgerMind driver no longer
  forces `max_retries=0` on generation and embedding profiles: both use
  LedgerMind's own `advanced.retry_attempts` default, read from the
  installed package (`embedding.max_retries` in `configs/ledgermind.json`
  is now `null`). The generation call timeout is LedgerMind's own
  `generation.timeout_seconds` default too (180 s in 5.5.2, was a harness
  300 s). In the v5 run 16 of 895 LedgerMind Core calls got an
  upstream 429 and were lost with no retry. Output limits stay at 16384 for
  every slot and `LEDGERMIND_ROUND_SEMANTIC_OUTPUT_BUDGET` stays 16384, by
  the LedgerMind author's decision; both now stand in the manifest as
  `ledgermind.settings_deviations` (the installer's 2048 fallback for
  object_resolution and background is a LedgerMind installer bug; Core's
  own round-semantic default is 8000).
- **Memory routes retry the shared quota's 429; Hindsight, Cognee and
  LedgerMind show failed and cut memory calls:** every memory route proxy
  (ReMe, Hindsight, Cognee, LedgerMind core, mem0, Letta, Honcho,
  Supermemory, Memobase, Graphiti, claude-mem) now waits and retries an
  upstream 429 on an LLM call (`Retry-After` honoured, else 1, 2, 4 ... s,
  at most six retries and never past the route's own request timeout, each
  attempt through the shared limiter) instead of handing it to the memory
  product. The 429s come from the benchmark itself: all arms, shards and the
  agent share one provider quota at once, which a real user running one
  memory with their own key does not hit. In the v5 runs ReMe lost 17
  extraction calls this way. The runner route (agent, judge, LangMem) is
  unchanged: those clients count and retry their own 429s. Each absorbed
  429 is a ledger row with `rate_limited_retry: true` and counts as
  `llm_rate_limited_retries`; only a call that still fails counts as
  `llm_upstream_failures`. Hindsight, Cognee and LedgerMind
  `memory_extraction` metrics now carry `extraction_length_truncated`,
  `extraction_upstream_failures` and `extraction_rate_limited_retries`
  (arm-wide route deltas from baseline0 to arm end); before, only ReMe and
  mem0 reported cut or failed memory calls, so the same failures on these
  arms were invisible. ReMe also reports `extraction_rate_limited_retries`.
- **Warm provider cache on memory calls is marked:** `run_summary` and
  `tools/audit_bundle.py` now flag an arm whose metered memory calls left
  fewer than 512 uncached input tokens per call on average, with at
  least half of input tokens cached. Every memory
  write carries transcript the run has not sent before, so only an earlier
  run of the same arm can explain that: the provider keeps cached prefixes
  across runs, and a per-run `prompt_cache_key` does not isolate them (v5
  check: the mem0 agent's first call of E3-P2, under a fresh run key, came
  back 2420 of 2431 tokens cached). The v5 mem0 rerun is the case that
  showed it: 77 extraction calls, 97.7% of input cached, 237 uncached
  tokens per call, memory $0.0147 against about $0.025 cold; other memory
  arms leave 950 to 2400 uncached tokens per call. The summary table
  marks such an arm's cost with `w` and drops its `raw_history`
  comparison; the audit prints a `warn:` line and keeps the score verdict
  and exit code as they were. LedgerMind is checked on its core gateway
  money calls.

- **No harness item cut for memory arms; Cognee proxy timeout = Cognee's own:**
  the Cognee, ReMe, LedgerMind and Honcho backends no longer cut recall to
  the scenario `top_k` after the product has shaped it. Each injects every
  item its own recall delivers (Cognee's plugin already applies TOP_K=5 and
  its own per-passage and per-context trims; LedgerMind keeps its shipped
  `context_limit` and soft budget; Honcho renders at most 5 lines itself).
  Before, the cut dropped Cognee's "Relevant entities" and "Related facts"
  blocks, which ride on the last item. `sqlite_fts5` keeps its own top_k=8
  and 4096 cap. The Cognee metering proxy's upstream timeout is now 6000 s
  (was 180 s): Cognee 1.6.10 calls `litellm.acompletion` with no timeout, so
  litellm's `DEFAULT_REQUEST_TIMEOUT_SECONDS = 6000.0` applies, and the proxy
  must not be stricter than the product.

- **Judge retries transient provider errors; mem0 cost split; mem0 at its
  shipped `max_tokens`:** the semantic judge's `complete_json` now retries
  HTTP 429/502/503/504 like agent calls (two retries, `Retry-After`
  honoured, one guard slot). Before, one 429 turned every judged field of a
  probe into `provider_error` and the literal fallback scored it incorrect
  (mem0 I3-P1 `child_state_mode` in the mem0+Hindsight check run). A judge
  call now books only its own usage and cost, on success and on failure,
  not the previous call's: `judge_batch` returns its batch's usage and
  cost with its verdicts, so parallel probes sharing one judge client
  cannot book each other's spend. mem0 extraction cost moves out of
  `cost_agent_usd` into
  `memory_cost_usd` (`metered_generation_gate`), as for LangMem; before,
  the ROI figure counted mem0's extraction as agent spend. The mem0 arm
  now runs at mem0ai 2.2.1's own `llm.max_tokens=2000` instead of 16384;
  `max_tokens` in `configs/mem0_oss.json` feeds `mem0_config_digest`, so
  bundles recorded before this change are not comparable by that digest;
  extraction replies cut at that cap are mem0's own behaviour and are
  counted in `memory_extraction.extraction_length_truncated`. Letta's dream
  calls, metered by its model front on the arm guard, join the same split
  (`metered_proxy`), and the Letta front and `/letta/` route now wait 600 s
  per model call, the OpenAI SDK default that Letta Code 0.34.98 itself
  uses, instead of cutting at 300 s.

- **ReMe runs at its shipped max_tokens:** the ReMe arm now asks the model
  with ReMe's own `max_tokens=65536` instead of our 16384. In the
  ledgermind-reme run one extraction call in the E1 family stopped at
  16384 tokens (`finish_reason=length`), ReMe stored nothing from those
  turns and E1-P1 got an empty recall. The per-shard proxy timeout rises
  from 180 s to 900 s so a full-length reply is not cut either, and the
  barrier floor from 600 s to 1200 s. Metering proxies now count
  `llm_length_truncated` and `llm_upstream_failures`; ReMe reports them as
  `extraction_length_truncated` / `extraction_upstream_failures`, and a
  length cut below ReMe's shipped cap fails the barrier loudly instead of
  probing an incomplete store.

- **No benchmark injection cap for memory arms:** the shared 4096-token
  injection budget no longer applies to memory systems. Each one injects
  what it delivers under its own developer limits, and a memory without
  a limit has none. Memobase now asks `user.context()` at its shipped
  default `max_token_size=1000`. Only the `sqlite_fts5` baseline keeps
  `memory_injection_budget_tokens` (4096); `raw_history` still injects
  the whole history and `no_memory` nothing. Bundle manifests record
  the cap actually applied per arm (`memory_injection_token_budget_tokens`
  is 4096 only for the `sqlite_fts5` bundle, `null` otherwise, with a
  per-arm map alongside).

- **Memory-arm audit fixes (active memory only):** no arm offers the probe
  agent memory tools any more; the generic `memory_tools` seam in the probe
  loop and claude-mem's MCP search tools are removed (memroi measures only
  what a memory injects on its own). ReMe runs Auto Dream once per
  transcript day, deduped across stages for the whole family run and
  in day order, as ReMe's own LongMemEval runner does. The mem0
  `codex_plugin` profile follows the plugin's own query guards (skip
  under 20 characters, cut at 6000). Stale deviation
  texts for LedgerMind and Memobase corrected; Hindsight's reranker
  endpoint takes `MEMROI_RERANKER_URL` like LedgerMind's; a race in the
  claude-mem stray-reaper test is fixed.

- **New arm `claude_mem`:** claude-mem 17.3.5 (thedotmack/claude-mem,
  npm `claude-mem`, Apache-2.0) run the way it runs under Codex: the
  recorded sessions are replayed through its own Codex hooks
  (SessionStart, UserPromptSubmit, PostToolUse, Stop) against a local
  claude-mem worker per scenario; its observer LLM writes observations and
  summaries; a probe reads the SessionStart context of a fresh session,
  injected whole. Observer calls go through a
  per-family metering route with the run's `memory_reasoning_effort`.
  Chroma vector search is on as shipped (local chroma-mcp via uvx,
  downloaded once into a shared cache). Like every arm, the probe agent
  gets no MCP tools: memroi measures active memory only.
  Package and plugin files are pinned by sha256. Deviations are listed in
  the manifest and in `docs/CLAUDE_MEM.md`.
- **New arm `memobase` (self-hosted Memobase):** runs the developer's own
  local stack (pinned `ghcr.io/memodb-io/memobase:0.0.42`,
  `pgvector/pgvector:pg17`, `redis:7.4`, all by digest) on a per-run
  docker network, with the official SDK (`memobase==0.0.27`, extra
  `.[memobase]`). One Memobase user per scenario family; each record is
  one `ChatBlob` (user and assistant text with `created_at` = the real
  message time) inserted with `sync=True`, the stage ends with
  `flush(sync=True)`, and the probe injects `user.context()` (shipped `max_token_size=1000`)
  (no chats, as the README and the developer's OpenAI patch call it). Server config stays at the shipped defaults apart from
  the model and embedding endpoints. Model and embedding calls go
  through the `/memobase/` metering route and settle into the run
  budget. Config `configs/memobase.json`, scenario
  `configs/scenarios/all-memobase.json`, offline tests in
  `tests/test_memobase_backend.py`.

- **Honcho arm (`honcho`):** Honcho's own Codex plugin
  (`@honcho-ai/codex-honcho` 0.1.1, pinned tarball and entrypoint)
  against a self-hosted Honcho v3.8.0 server in Docker (API, deriver,
  `pgvector/pgvector:pg15`, `redis:8.2`, all pinned by digest); no
  Honcho cloud, no Honcho key. The plugin's hooks run as Codex would run
  them (SessionStart recall, UserPromptSubmit, PostToolUse observe on the
  recorded clock, Stop writeback); the barrier waits for the plugin's
  queue to be delivered, the deriver queue to drain and Honcho's dream
  thresholds on the recorded clock. Honcho's LLM calls go through the
  metering proxy with the run's `memory_reasoning_effort` as every
  module's `thinking_effort`; embeddings use the local Nemotron at 1536
  dimensions. Probes read through a recall-only fork. Config
  `configs/honcho.json`, scenario `configs/scenarios/all-honcho.json`,
  plugin fetcher `tools/fetch_honcho_plugin.py`.

- **New arm `supermemory`:** Supermemory Local (`supermemory-server`
  0.0.9, pinned by version and sha256 per platform) with the official
  `codex-supermemory` plugin (1.2.1) over local REST v5, run the way the
  developer ships it: the plugin's Stop hook saves each turn (real
  message times in the transcript), the barrier waits until the server
  has processed the session and finished dreaming, and each probe opens
  a fresh session and gets the plugin's profile and recall blocks
  verbatim. The server's memory model is
  the run's model through the metering proxy with
  `memory_reasoning_effort`, so its cost is metered; embeddings are the
  server's built-in local model. No cloud service is used. New
  `harness/supermemory_server.py`, `configs/supermemory.json` and
  `configs/scenarios/all-supermemory.json`.
- **New arm `langmem` (LangChain LangMem 0.0.30):** the background
  memory manager (`create_memory_store_manager`, background-quickstart
  wiring: fixed `("memories",)` namespace instead of the factory's
  per-user template, every other factory argument at its shipped
  default) processes each finished turn (user, assistant, tool calls
  and tool results in OpenAI chat format) into a LangGraph
  `InMemoryStore` with an embedding index on the shared embedder;
  probes read `store.search` at the shipped default limit 10 (the
  scenario `top_k=8` is not applied by this arm). Manager generations
  use the run model, temperature and `memory_reasoning_effort`, and are
  metered on the arm guard. Install with `pip install '.[langmem]'`; run
  `configs/scenarios/all-langmem.json`.
- **Real message times for every arm:** history messages carry the
  recorded source time from the corpus. `raw_history` shows a `time`
  field, `sqlite_fts5` shows the time on each recalled row (not indexed),
  and the Codex rollouts fed to LedgerMind, ReMe, Hindsight and Cognee use
  the real times (monotonic, millisecond steps) instead of the run clock.
  mem0 OSS cannot take a timestamp and is unchanged.
- **Deterministic answer matching first (`canonical-v1`):** rubric-v3
  literal matching ignores Unicode forms, quotes or backticks at either
  end, trailing punctuation and quantity unit spellings (`pixels`,
  `milliseconds`, `secs`), so format variants are decided by code before
  the judge sees anything.
- **Judge disclosure:** judged evaluations keep `literal` (the
  literal-only success and statuses); metrics add `literal_probes_passed`,
  `judged_probes_passed` and `literal_fields_correct`; the manifest judge
  block adds `agent_model`, `same_model_as_agent`,
  `literal_canonicalizer` and `literal_score_preserved`. Live configs
  whose judge is the agent model must set `judge_allow_same_model: true`
  (all shipped configs do).
- **Repeats and pass^k:** `repeats: <n>` runs a configuration n times and
  writes `<name>-repeats.json` with pass^k, pass@k, the per-run pass rate
  spread and flaky probes (`harness/repeat_metrics.py`).
- **Human-check tooling:** `tools/judge_audit.py` (blind judge-verdict
  sheet, agreement, Cohen's kappa, upgrade precision),
  `tools/gold_review.py` (blind second review of gold labels scored with
  the benchmark matcher) and `tools/heldout_commit.py` (salted commitment
  to a private held-out set). See `docs/EVALUATION_INTEGRITY.md`.

- **Dead-code removal:** deleted the one-off corpus tooling
  (`tools/convert_corpus_to_sessions.py`, `tools/redact_corpus.py`,
  `tools/memory_necessity_gate.py`), the legacy corpus/session schema
  modules (`harness/schema.py`, `harness/session_schema.py`) and their
  tests (`tests/test_session_schema.py`, `tests/test_action_answer.py`); none
  were reachable from `tools/run_session_baselines.py` or
  `tools/rescore_session_bundle.py`. `tests/test_memory_necessary.py` keeps
  the live v2/mini rubric invariants inline. Corpus data (v1 and v2) is
  unchanged.
- **Declared semantic judge (`semantic-judge-v1`, protocol v5 / rubric v3
  unchanged):** scenario configs may set `judge_enabled: true` (plus
  `judge_model` / `judge_reasoning_effort` / `judge_temperature` /
  `judge_max_output_tokens`, read only from the scenario overlay — never
  from `configs/provider.json`, so `LEGACY_GOLDEN` is untouched). After the
  literal evaluation, one judge batch call per probe
  (`harness/session_action_judge.py`, pinned prompt digest in the manifest)
  may upgrade literally `incorrect` `closed_literal`
  fields to `correct` when the recorded value denotes the expected meaning
  (synonyms/paraphrases). Guards are enforced in code: `unknown`/empty and
  forbidden values are never sent and keep their status, literally correct
  fields are never sent, `quantity`/`csv_set` stay exact, and any judge
  failure falls back per field to the literal status. Judge calls share
  the arm `BudgetGuard`/limiter/gate (`max_calls` derivation adds one slot
  per job) and never enter the agent wire or `calls.jsonl`; runs without
  the judge are byte-identical to before. `tools/rescore_session_bundle.py
  --semantics semantic` applies the same overlay offline to existing
  bundles as sensitivity analysis only (`headline: false`, source bundle
  untouched).
- **Optional in-arm parallelism (`workers`, default 1):** scenario configs
  may set `workers` (int >= 1). With `workers=1` runs are byte-identical to
  before. With `workers>1`, probes of one arm run on a thread pool:
  providers are per-thread but share the arm's single `BudgetGuard` and a
  single `ProviderQuotaLimiter`; traces are reassembled in job order and
  `calls.jsonl` rows are ordered deterministically by (job index, provider
  record order), so bundle content does not depend on scheduling. A
  `budget_exceeded` trace no longer aborts not-yet-started probes (the
  shared guard rejects their calls instead). mem0 extraction calls bypass
  the quota limiter (separate capped budget, see `memory_extraction`).
- **External subprocess hooks (`hooks_file`):** scenario configs may
  declare a hook registry (`configs/hooks.json` empty by default,
  `examples/hooks/hooks.example.json` as a full example). Six events
  (`memory_recalled`, `session_start`, `pre_tool_call`, `post_tool_call`,
  `provider_error`, `session_end`) fire as JSON stdin → JSON stdout
  subprocess calls; `pre_tool_call` may `allow`/`block` (synthetic
  `hook_blocked`/`hook_error` rejects that never reach the simulator),
  everything else is observe-only, with no parameter `modify` and no
  context injection. Registry identity and script digests are pinned in
  the manifest and invocations are recorded in traces/metrics. No
  protocol bump (wire unchanged, stays v5): bundles without `hooks_file`
  are byte-identical to before and legacy v4/v5 bundles still verify.
  The memory-necessity gate remains hook-free.
- **Memory-necessary corpus v2 + rubric v3 (protocol v5):** new frozen
  season dataset `data/memory-lifecycle-2026-11-22-v2/` (12 scenarios,
  24 probes, 65 fields; events/sources byte-identical to v1) where every
  field is a literal/typed-quantity/csv-set value that is verbatim in the
  probe evidence, absent from public inputs, and jointly unguessable
  without memory (MN-1..MN-12, enforced by the schema4 validator and the
  empirical panel gate in `tools/memory_necessity_gate.py`: no-memory
  0/24 under 5+2 attempts, raw-history oracle 24/24 after ≤2 form reforms,
  no modal-suspect fields). Rubric v3 removes `manual_review` entirely;
  the only canonical refusal is exactly `unknown`. The agent protocol
  bumps v4 → v5 (`rubric_version` in manifests; v4 legacy bundles with
  rubric v2 remain verifiable, legacy scoring preserved). Mini fixture
  migrated to schema4/rubric v3. `tools/rescore_session_bundle.py` provides
  offline v3-semantics rescoring of v1 bundles as sensitivity analysis
  only (`headline: false`); v1 results are never rescored as headline.
- **Sticky prompt-cache routing (`prompt_cache_key`):** Meta's prefix
  cache is per backend, and without a routing key repeated prefixes
  landed on random backends (real-corpus raw_history: ~20% cached
  tokens, all-or-nothing per call despite byte-identical prefixes).
  The live provider now sends a per-run, per-task `prompt_cache_key`
  (provider config `prompt_cache_key: true`, default off), routing all
  steps of a probe to one backend: real-corpus cache hit rose to
  ~70-76% on every arm and accounted raw_history cost fell ~3x, with
  scores and outcomes essentially unchanged (one E1-P2 wording flip
  into `manual_review`). A fresh nonce per run keeps runs cold-start
  comparable instead of inheriting another run's cache state.
- **Real Chat Completions tool-calling wire (protocol v4):** the
  action loop now uses native `tool_calls` instead of a JSON envelope
  in assistant text: providers emit tool calls (Chat Completions
  `tools` + `tool_choice: "auto"` — Meta rejects `"required"`), the
  simulator's answers come back as `role=tool` messages with matching
  ids, and each result carries `remaining_actions`. `raw_history`
  now injects the verbatim session-message prefix (including
  `tool_calls`; converter placeholder markers scrubbed), and FTS5
  indexes tool-call-only messages by their calls. Verified live
  against Meta Model API (mini: raw_history/sqlite_fts5 3/3,
  no_memory 0/3).
- **Corpus checkpoint fix (E2-P1):** stage checkpoints now map to the
  exact stage-boundary message count instead of being extended to the
  next turn boundary. E2's giant turn previously extended the P1
  checkpoint to the end of the scenario, leaking all of stage S2 into
  P1's context (126 → 67 messages; regenerated `sessions.json`, new
  digest in tests). Converter and schema validator updated; other
  scenarios unchanged.
- **Config layout (`configs/`):** one provider preset
  (`configs/provider.json`, direct Meta Model API constants) plus
  per-scenario run configs (`configs/scenarios/<id>.json`, `all`,
  `mini`, live variants) referencing it via `provider_file`; the
  runner merges provider keys underneath scenario keys and supports a
  `scenarios` filter. Replaces the deleted lifecycle presets and the
  self-contained `examples/session-baselines/` configs.
- **Single-path consolidation (Codex action-task only):** removed every
  contour not related to the Codex-style action-task imitation — the
  plain single-turn protocol, the legacy v0.1 runner and all memory
  adapters (plus the `lab/` compose stack), the v0.3 station
  (CLI/UI/compare/proxy/billing), the lifecycle presets and runner,
  preview/smoke/pilot result bundles, and station documentation.
  The benchmark now has one runner
  (`tools/run_session_baselines.py`), one protocol (`action_task`),
  and three built-in memory backends (`no_memory`, `raw_history`,
  `sqlite_fts5`). Historical releases below are unchanged history.
- **Provider quota limiter and atomic budget reservation (retained):**
  live providers acquire TPM/RPM tokens from a shared
  `ProviderQuotaLimiter` (`provider_rpm`/`provider_tpm`) before every
  HTTP attempt, and `BudgetGuard.reserve()` consumes the call slot
  atomically before the attempt. Live configs in
  `examples/session-baselines/` are self-contained (direct Meta Model
  API `https://api.meta.ai/v1`, model `muse-ember-1.1`, flat
  `reasoning_effort`, pinned Standard rates input $0.07/M / output
  $0.35/M, `api_key_env: MODEL_API_KEY`, `provider_token_file`; the
  legacy `openrouter_token_file` key is still folded in). Meta
  documents a free promotional window for this model until
  2026-12-15; afterwards the pinned rates apply. Offline mock
  verification is unchanged.
- **Action-task session baselines (`harness/session_action_baselines.py`,
  `harness/session_action_providers.py`, `tools/run_session_baselines.py`):**
  additive message-level action protocol with memory injection inside
  `action_history`, strict v3 JSON-schema output, deterministic simulator,
  typed v2 assertion scoring, three arms (`no_memory`, `raw_history`,
  `sqlite_fts5`), offline recording mock by default and a gated live provider
  with a pre-call budget guard. New `examples/session-baselines/mini.json`
  and lightweight per-bundle verifier.
- **Removed the Claude Code host adapter:** deleted the Claude Code hooks
  adapter module, its tests and the CLI hook simulator document;
  removed the arm from the registry, all 14 presets and their tests, and
  deleted the `LocalProductHarness` orchestration block from
  `tools/run_memory_lifecycle.py`. `claude-mem` remains an ordinary memory
  adapter.

## 0.3.0 — 2026-12-06

Scientific benchmark station, plug-in SDK, browser workbench, multi-run variance,
and crash-resilient execution release.

- **Scientific station & `memroi-0.3` bundles (`harness/station.py`, `harness/spec.py`):**
  Declarative `ExperimentSpec` configuration with deterministic `spec_sha256`,
  round/event ingest granularity, `action_loop` / `single_shot` agent modes,
  `rendered_prompt_sha256` per probe, three-layer cost accounting
  (`actual_provider_usd`, `model_priced_usd`, `reference_usd`), latency
  percentiles (`p50`/`p95`), and 5-file bundles (`manifest.json`, `metrics.json`,
  `probes.jsonl`, `calls.jsonl`, `billing.json`).
- **Browser Workbench (`memroi ui`, `harness/ui.py`):** Self-contained offline
  web GUI with Experiment Builder, preset specs (`examples/specs/01..05`),
  custom adapter & `adapter_options` table editor, live run status, 5
  interactive charts, report exporter, and one-click Bundle Verifier.
- **Verification & 5-chart comparison (`memroi verify-bundle`, `memroi compare`):**
  Independent bundle integrity checker (recomputing accuracy, error taxonomy, and
  tokens from `probes.jsonl`, checking digests, metering scope, and secret
  redaction) plus cross-arm parity checks, GFM leaderboard tables, and 5 SVG
  charts (`accuracy-vs-cost.svg`, `cost-breakdown.svg`, `token-breakdown.svg`,
  `latency-profile.svg`, `error-taxonomy.svg`).
- **External Memory Plug-in SDK:** Configurable REST `http_generic` adapter
  (`adapters/http_generic.py`), dynamic `module:Class` / `path.py:Class` external
  loader (`adapters/__init__.py`), `ArmSpec.adapter_options`, and `memroi
  scaffold-adapter <name>` generator.
- **Statistical rigor & crash resilience:** `execution.repeats >= 1` executing
  isolated `rep-1..rep-N` replicates with pooled + per-run `variance` (`mean`,
  `std`, `min`, `max`) and SVG horizontal/vertical error bars; per-scenario
  `checkpoint.json` and `memroi experiment --resume` skipping completed
  scenarios while stitching OpenRouter billing segments via
  `combine_key_usage_segments()`.
- **Adapters, proxy, and provider hardening:** Added `no_memory` control
  baseline (`adapters/no_memory.py`), `zep` adapter (`adapters/zep.py`), live
  HTTP contract fixes for `reme` and `supermemory_local`, `ServiceMeteringProxy`
  with Identity Firewall (`harness/proxy.py`, `memroi-proxy`), OpenRouter billing
  reconciliation (`harness/billing.py`), `apply_field_contracts()` for `E2-P2` /
  `E3-P1` / `E3-P2`, hardened `OpenAICompatibleProvider` retry/parse logic, and
  `memroi` CLI (`init`, `run`, `doctor`, `proxy`, `verify`, `experiment`,
  `verify-bundle`, `compare`, `ui`, `scaffold-adapter`).

## 0.2.0 — 2026-12-06

Adapter preview release. No live service, key, image pull or network was used.

- Added six adapters: `reme`, `cognee`, `hindsight`, `supermemory_local`,
  `claude_mem` and `ledgermind`, each with a documented public HTTP contract,
  deterministic fallback and loopback payload tests.
- Extended the v0.1 contract with an optional `drain_usage()` hook, optional
  descriptors (`mode`, `deviations`, `limits`, `healthcheck`, `docs_url`,
  `license`) and manifest labels while keeping v0.1 reports at
  `schema_version: 1` / `protocol: "memroi-0.1"`.
- USD for reported memory usage is computed by the harness from the pinned
  price table. Without explicit usage the result is `unmetered` and
  `cost_scope: "agent_only"`; `total_usd` remains agent-side only.
- Added deterministic `results/preview-v0.2/` bundles for all eight arms and
  `tools/make_preview_bundles.py --check`. Bundles are `non-parity`
  `self_test` fixtures, contain no probe answers and are not a leaderboard.
- Updated README, methodology, submissions, third-party notices, licensing,
  governance, security and contributing for eight arms and their license,
  COI and deviation disclosures.
- Known gaps: no live smoke, no rendered per-probe prompt hashes, no held-out
  split, no variance or independent reproductions, no service-side metering
  proxy. v3/v4 Supermemory endpoints sunset on 2026-12-31; LedgerMind's pilot
  configuration and closed Core remain unavailable publicly.

## 0.1.0 — 2026-12-06

Protocol v0.1, first public release.

- Published the real memory-lifecycle corpus with minimal redaction:
  12 scenarios, 24 probes, 73 fields, 1240 source messages, 5 sessions,
  323 source rounds (3351 event rows). Real corpus and rubric under CC BY 4.0.
- Added deterministic `tools/redact_corpus.py` with two rules,
  hash recomputation, `validate_corpus` and offline `--check`.
- Added the dependency-free harness core: schema, evaluator, cost, metering,
  guards, config and providers.
- Added `raw_history` baseline adapter (full history up to each probe; no
  `top_k` window) and a thin Mem0 HTTP adapter using `top_k` and a `user_id`
  filter for `/search`.
- Cost is agent-side only: `cost_scope: "agent_only"`. Mem0 memory cost is
  `memory_cost_status: "unmetered"`; the raw-history baseline reports
  `not_applicable`. `token_amplification_vs_raw_history` uses agent input
  tokens against the per-probe full-history baseline: exactly 1.0 in the
  offline mock self-test, possibly >1.0 with a real provider because of
  system/agent-view prompt overhead.
- Added the CC0 synthetic `examples/mini-15-rounds` quick start.
- Added documentation: methodology, governance, licensing, redaction,
  provenance, third-party notices, submissions, contributing, security.
- Archived the internal author-run pilot appendix with an explicit
  "not a leaderboard" banner and COI disclosure. Its digests refer to the
  original corpus, not the published derivative.
- Known protocol gaps: no held-out split, no repeated-run variance, no
  independent adjudication, no public leaderboard. Scoring changes will be
  versioned and never applied retroactively.

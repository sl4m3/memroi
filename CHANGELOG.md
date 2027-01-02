# Changelog

## Unreleased

- **Updated `mnemocore` arm pin `8.4.0` → `9.0.0` and matched stdio compact
  rendering across all core tools (protocol unchanged; published `v9-season1`
  dataset not recomputed):** bumps the optional extra and pin to
  `mnemocore==9.0.0` (tag `v9.0.0`, commit `1651a7d`), picking up shipped
  v9.0.0 MCP defaults (`max_total_chars=4_000` newest-first with sentence
  boundaries, `memory_get` paging at `4_000` chars plus focused
  `memory_get(query=...)` up to `3_000` chars, short-correction pointers,
  forgiving tool-argument parsing, CJK bigrams, literal identifier/path search,
  and explicit UTC `time_zone=timezone.utc` matching Python callers).
  `harness/mnemocore_backend.py` now calls `server.render_compact(name, payload)`
  for every compact tool call (`memory_search`, `memory_get`,
  `memory_history`), matching `mnemocore-mcp` stdio framing byte-for-byte
  (`memory_search` with `response_format="full"` remains compact JSON). Remains
  tool-backed standalone MCP-only (the optional experimental plugin
  `recall-hook` is off in a plain package/MCP install). Zero LLM or embedding
  calls (`memory_cost_status="not_applicable"`).

- **Updated `mnemocore` arm pin `8.1.0` → `8.4.0` and matched stdio compact
  search rendering (protocol unchanged; published `v9-season1` dataset not
  recomputed):** bumps the optional extra and pin to `mnemocore==8.4.0`
  (tag `v8.4.0`, commit `c6189d8`), picking up shipped `v8.2.0`–`v8.4.0`
  retrieval/reliability upgrades (plural/singular recall, faster dated search,
  distinct passage packing, deterministic tie-breaking, exact short-ID
  resolution, `weak_match`, structural `later_related` ranking, and
  `V3StdioMCPServer.render_compact_search()`). For compact `memory_search`
  calls, `harness/mnemocore_backend.py` now calls
  `server.render_compact_search(payload)` — matching `mnemocore-mcp`'s shipped
  stdio text framing instead of re-serializing compact search payloads as JSON
  (`response_format="full"` and other tools remain JSON). Zero LLM or embedding
  calls (`memory_cost_status="not_applicable"`).

- **Updated `mnemocore` arm pin `8.0.0` → `8.1.0` (protocol unchanged; published
  `v9-season1` dataset not recomputed):** bumps the optional extra and pin to
  `mnemocore==8.1.0` (tag `v8.1.0`, commit `0a9727d`), picking up shipped
  v8.1.0 production defaults and fixes (`MAX_CALLER_TOTAL_CHARS=12_000`
  clamping caller overrides, `DecayConfig.kind_aware(min_factor=0.9)`,
  `enable_ppr=False`, date-filter fallback when a period returns empty, and
  hardened framing/recall-hook/snippets/lineage checks). Adapter code and
  scoring are unchanged; zero LLM or embedding calls
  (`memory_cost_status="not_applicable"`).

- **Semantic judge `semantic-judge-v2` (unified manual-check standard):** the
  judge prompt now applies the shared standard (alias-substring and
  discriminating-token rules; field boundaries such as visibility ≠ static,
  handler ≠ immediacy, the `demo` token, activation aliases). Guards, payload
  keys and literal fallback are unchanged; protocol/rubric unchanged and the
  published `v9-season1` dataset is not recomputed.

- **Updated `mnemocore` arm pin `7.5.0` → `8.0.0` (protocol unchanged; published
  `v9-season1` dataset not recomputed):** bumps the optional extra and pin to
  `mnemocore==8.0.0` (tag `v8.0.0`, commit `c69b1b7`), picking up shipped
  v8.0.0 MCP defaults (`tools="core"` listing 3 read-only tools,
  `response_format="compact"`, `max_total_chars=6_000`, `memory_get` paging at
  `12_000` chars, `later_related=2`). Zero LLM or embedding calls
  (`memory_cost_status="not_applicable"`).

## 1.2.0 — 2026-12-18

- **Added `kyb_journal` arm registration (protocol unchanged; published
  `v9-season1` dataset not recomputed):** the local Session Journal of
  KYB (`alex09x/kyb` `v0.10.9`, MIT, built from source), filled through
  its shipped Codex hooks with recorded times and read through its five
  read-only stdio MCP tools. `journal wait` must confirm the event count
  and a vector for every chunk before each probe (`configs/kyb_journal.json`,
  `configs/scenarios/all-kyb-journal.json`, `docs/KYB_JOURNAL.md`). Zero
  LLM calls; embeddings from the pinned local Granite model
  (`memory_cost_status="not_applicable"`).

- **Added `mnemocore` arm registration (protocol unchanged; published
  `v9-season1` dataset not recomputed):** in-process local SQLite engine
  (`mnemocore==7.5.0`, MIT, zero runtime dependencies) paired with its
  shipped read-only `V3StdioMCPServer` probe tools (`configs/mnemocore.json`,
  `configs/scenarios/all-mnemocore.json`, `docs/MNEMOCORE.md`). Zero LLM or
  embedding calls (`memory_cost_status="not_applicable"`).

- **New MemROI Index (minor: methodology change):** the derived
  leaderboard index is replaced by one index, measured as a distance to
  an ideal point that scores 100: `raw_history` accuracy (Q = 1), a
  local build with cost 0, and the agent cost of `no_memory`. Nothing
  can exceed 100. Per arm, with F fields, the wrong (W) and unknown (U)
  field means and the penalty λ ≥ 1 (default 10):
  `Q = (F - U - λ*W) / F`, `agentX = C_agent / C_no`,
  `buildX = C_build / (R*k*C_no)`, `turnX = max(agentX + buildX, 1)`,
  `index = 100*Q / sqrt(turnX)` (sign-safe). There are no medians, so
  an arm's score depends only on its own numbers and on `C_no`; the
  weight `w` is removed. The agent/memory price ratio `k` (presets 1,
  10 and 40; k = 1 is the measured case) and the protocol constant
  R = 323 rounds / 24 probes set the build/agent trade-off. On the
  Space (`spaces/leaderboard/`), §02 is now three axes (accuracy, agent
  cost, build cost per turn), and the main table has a biggest-lever
  column.

- **Migration note (λ = 10, k = 1):** the order of all 13 memory arms
  is unchanged versus 1.0.1. Index values change: ledgermind 41.267 →
  41.460, langmem 40.026 → 40.146, claude_mem 37.837 → 38.697,
  hindsight 32.212 → 32.722, honcho 24.640 → 24.698. The raw_history
  reference moves 27.949 → 20.513 and is now the same at every k.
  Recorded field outcomes and simulated costs are unchanged.

- **Loom arm registered (protocol unchanged):** new external arm `loom`
  (ClickHouse Loom self-hosted stack + pinned Codex plugin hooks +
  readonly MCP) behind `configs/scenarios/all-loom.json`; 16 arms /
  14 cycle invocations. Shipped pin is 1.4.2 and live runs through the
  runner are mechanically gated until the pin reaches 1.5.0
  (`validate_config`); the arm is exercised by offline tests and the
  direct-backend live smoke (`MEMROI_LOOM_LIVE=1`). Published season
  `v9-season1` is not recomputed.

- **Space leaderboard data cleaned:** removed unused provider-reported
  cost fields from the Space copies
  `spaces/leaderboard/data/leaderboard.json` (9 fields per arm) and
  `leaderboard.csv` (7 columns); the canonical `v9-season1` dataset
  files, the ranking and prices from `cost-simulated.json` are
  unchanged; `memory_cost_status` is retained.

## 1.0.1 — 2026-12-17

- **Honcho adapter fix and re-run:** corrected the Honcho arm adapter
  (workspace-wide search, official `peer_id`/`session_id` semantics,
  `get_peer_context`) and re-ran Honcho 5 times
  (r1–r5-2026-12-17): judged 90.8 → 92.2, manual 90.6 → 92.0,
  probes 13.2 → 14.4, simulated total cost $0.3246 → $0.2883 per run
  (simulated memory $0.2612, agent $0.0271).
- **Revision `v9-season1` reissued in place as benchmark 1.0.1:** updated
  leaderboard and manual audit (650 judged field rows: 443 judge
  upgrades, 207 judge refusals, agreement 93.54%, Cohen κ 0.8431,
  upgrade precision 99.77%); digest registry now holds 109 entries;
  READMEs and histograms updated. Derived index at defaults (λ=10,
  w=0.5): honcho 17.176 → 24.640, M_build 0.29414218 → 0.26950180,
  ledgermind 42.083 → 41.267, langmem 40.989 → 40.026,
  claude_mem 38.835 → 37.837; top-5 order unchanged. Rubric and scoring
  rules are unchanged.

## 1.0.0 — 2026-12-15

- **Public leaderboard Space:** added the interactive static Space
  [`memroi/memroi-leaderboard`](https://huggingface.co/spaces/memroi/memroi-leaderboard)
  (source: `spaces/leaderboard/`), displaying the published
  `v9-season1` snapshot; the dataset remains the source of truth.
  Display only — protocol, scoring, and data unchanged.

- **Documentation overhaul; benchmark version 1.0.0 is the first version:**
  `README.md` restructured around an offline quick start and a compact
  15-arm matrix (LangMem details moved to `docs/LANGMEM.md`, Supermemory
  setup to `docs/SUPERMEMORY.md`, mechanics canonical in
  `docs/EVALUATION_INTEGRITY.md`, new index `docs/README.md`);
  `GOVERNANCE.md`, `SECURITY.md`, `THIRD_PARTY_NOTICES.md`,
  `DATA_PROVENANCE.md`, `REDACTION.md`, and `LICENSING.md` aligned with
  the shipped harness (protocol v9, upgrade-only judge, hooks as declared
  configuration, bundle-digest registry); GitHub issue forms in
  `.github/ISSUE_TEMPLATE/` and a rewritten `CONTRIBUTING.md` absorb the
  contributor workflow prepared in PR #25 with corrected facts — no
  public dataset, leaderboard, or season artifacts are claimed, as none
  are published yet; `SECURITY.md` now points to GitHub Security
  Advisories for private reports. `pyproject.toml` and `CITATION.cff`
  are set to 1.0.0, and this changelog is collapsed to the single first
  version below. Documentation and version fields only; no code,
  protocol, or scoring change.


- **Protocol v9: HTTP 500 is transient in both retry layers, gateway
  overload pauses are exponential, and the cycle driver is renamed:**
  `ACTION_PROTOCOL_VERSION` / `AGENT_PROTOCOL_VERSION` bump 8 → 9
  (`CITATION.cff` 1.0.0). A 500 is now retried wholesale, without
  parsing the error body, in the agent/judge client (which keeps its
  v8 policy unchanged: transient 429/500/502/503/504, 7 retries,
  combined sleep-class cap 8, base 1 s doubling capped at 64 s with
  equal jitter and an exactly honoured `Retry-After`) and in the
  metering gateway's overload branch: the former fixed overload
  pauses are replaced by exponential pauses from a 2 s base (2, 4, 8, 16, 32 s),
  up to 5 retries, honouring a valid `Retry-After` exactly (capped at
  60 s; an invalid header falls back to the exponent). The gateway
  stays deterministic (no jitter); the runner route keeps gateway
  retries off, and the embedding leg is never retried. The verifier
  accepts protocol versions {4, 5, 6, 7, 8, 9} with their history
  strings, so genuine v8 (and earlier) bundles still verify and
  rescore. The production cycle driver is `tools/run_cycle.py` (tests
  `tests/test_run_cycle.py`, no shim): it runs the 13 invocations /
  15 arms sequentially with a $3.0 cap per invocation on generated
  effective configs (shipped configs are never modified), gates G1–G7
  after each invocation, stops at the first failed gate, and supports
  `--dry-run` / `--preflight-only` / `--resume` with state under
  `<runs-root>/_cycle-<label>-state/` (an existing `out_dir` is never
  overwritten). Its default label is now
  `cycle3-v9`, and its G6 cost gate passes on factual
  `cost_complete` or on a complete simulated price
  (`memory_cache_cost.complete` with `total_simulated_usd` present),
  recording the factual `cost_complete` value in state either way —
  no manual waiver. Scoring, the wire contract and the corpus are
  unchanged.

- **Automatic cache-independent comparative pricing is now the stated
  pricing policy (summary v4, `SUMMARY_VERSION = 4` in
  `harness/run_summary.py`):** the provider cache is content-addressed
  within one account, so a per-run `prompt_cache_key` — present in the
  requests and declared at run level in the manifest
  `gateway_prompt_cache_key` block — does not isolate runs (live
  measurement 2026-12-13: a fresh key still came back 9716/9765 tokens
  cached on the first extraction call). The comparative price is
  therefore computed automatically at summary time (`summarize_run`),
  never post-hoc by hand and never from the provider's bill: the agent
  leg by `simulate_agent_bundle` over the bundle's recorded calls
  (empty cache per run × arm × leg × model scope), the memory leg by
  `simulate_memory_chains` over the metering-proxy hash chains, into
  `total_simulated_usd` (`total_simulated_reason` when unavailable;
  `memory_cache_cost` carries `simulated_usd`, `no_cache_usd`,
  `actual_usd`, `complete`, `reason`). The booked provider cost
  (`cost_usd`, `memory_cost_usd`) and cache-hit statistics
  (`memory_cache`: `cached_share`, `prompt_tokens`, `cached_tokens`,
  `uncached_tokens_per_call`, `warm`; `memory_cache_warm`) are disclosed
  in the same arm rows. A warm cache does not by itself make an arm's
  simulated price incomparable when the simulated block is complete;
  `cost_complete` stays a separate factual line about the provider's
  metering (it can be `false`, e.g. for a missing `metering_complete`,
  with a complete simulated block), and the runner's budget guard still
  settles on the factual provider bill. The table's `comparable` flag
  is unchanged and still requires `cost_complete`, no broken probes and
  not `memory_cache_warm` on both sides — the `*`/`w` markers keep
  naming those causes — so price comparability by simulation and the
  table flag are now stated as two distinct lines in
  `docs/EVALUATION_INTEGRITY.md` ("Automatic cache-independent
  comparative pricing") and `README.md`. Documentation only; no code
  or protocol change.

- **LedgerMind: pin core release 5.7.0:** `configs/ledgermind.json` pins release `5.7.0` with `bundle_sha256` `0a72e3da19ab2a1b6b091a99ddec47a870a0fcfa0008df984b75909939e3e67e` in its `release` block.

- **Honcho: silent losses fail the family; deriver, dream and embedding work is
  checked at the barrier:** the proxy hop waits the provider's `timeout_s` (300
  s; it was a fixed 180 s, `HONCHO_PROXY_REQUEST_TIMEOUT_S` in
  `harness/honcho_server.py`). A 400 the provider sends inside a family's LLM
  window fails that family (`llm_4xx_silent`): in the shipped configuration
  (`structured_output_mode` unset) Honcho's structured-output path catches the
  `BadRequestError` and stores an empty result with no error. The route is
  shared by the parallel families and its ledger names no family, so such a 400
  fails every family whose window covers it, including families whose own calls
  succeeded: a silent 400 is a proven loss, so the arm is not comparable either
  way, and failing every covering family keeps the family that lost data from
  being scored as memory weakness. A 400 the route refuses itself (a streamed
  body) is counted in `llm_4xx` but is not silent: Honcho's streaming path does
  not catch it, so the error reaches the caller; the deriver and the dreamer do
  not stream in this image, so the harness does not reach this refusal. After
  the drain, a queue item of the family's workspace that ended with an error,
  of any task type (`deriver_failed_items`), or fewer stored messages than the
  plugin's own chunking sends fails the family; extra stored messages, from a
  batch the plugin sends again after a failed upload, are counted
  (`duplicate_messages`). A torn line in the plugin's queue file (a non-blank
  line that does not parse) fails the family (`torn_queue_lines`). A dream run
  that ended `failed` fails its family (the dreamer swallows specialist
  exceptions); runs that ended `interrupted` (set only by the 24-hour sweep,
  and the item is re-run) or are still `running` at the check are counted
  (`dreams_interrupted`, `dreams_unfinished`). Zero explicit conclusions is a
  warning (`families_without_conclusions`), not a failure, and so is an
  unreadable conclusion count (`conclusion_read_errors`); a workspace count
  read is retried up to 3 times before the family fails (`db_read_retries`).
  The barrier waits for the family's pending, due embedding rows (messages and
  live documents) before the dream request, so the dreamer's vector searches
  see them, without shortening the dream's own time, and again before the cost
  settle; a timeout or a failed read is counted, not failed, because the
  plugin's SessionStart recall sends no search query. A vector row the vendor
  marks `failed` after its 20 attempts fails the family
  (`embedding_sync_failed`). A deriver answer cut at `max_tokens` is counted
  (`extraction_length_truncated`); a cut that leaves no explicit facts is
  refused by the deriver and fails the family through the queue after its
  retries. Hooks slower than the plugin's own timeouts are counted
  (`hooks_over_vendor_timeout`). The manifest declares the snapshot recall, no
  MCP (the benchmark injects only), embedding cost and MCP calls as constants,
  1536-wide embeddings as a `dimensions` cut of the 2048 that the other arms
  configure, insert-time `created_at`, and that the plugin's commit (2b0444cc)
  is the developer's stated commit, not confirmed by an artifact: the run
  verifies the entrypoint and package.json sha256 pins only. `.env.example` and
  `configs/honcho.json` now give the plugin path under `memroi-env`.

- **Gateway `prompt_cache_key` on every route (retrospective entry for
  846c799; no protocol bump):** commit 846c799 stamps a `prompt_cache_key`
  onto key-less LLM requests on ALL `GatewayProxy` routes
  (`harness/metering_proxy.py`), not only LangMem's: a request without a
  string key gets `memroi-gw-<gateway base>-<route>`, where the base is
  minted once per gateway instance (one runner invocation). An existing
  string key is never overwritten, the splice is byte-preserving, and the
  key used is recorded per ledger row (`prompt_cache_key`). Why: the
  memory legs (extraction/dream) send no key themselves, and without one
  the provider's content-addressed prefix cache was shared across runs
  (in-repo evidence: a fresh mem0 run's first extraction call came back
  ~99% cached, `metering_proxy.py:996-1007`; v5: 2420/2431 tokens cached
  under a fresh key, `run_summary.py:76-77`). The owner's live measurement
  (2026-12-13) shows the stamp does NOT isolate runs on this provider:
  9716/9765 tokens came back cached under a fresh key — the stamp makes
  routing visible in the ledgers, it does not guarantee cache isolation,
  and the warm-cache detector in the summary remains the guard. The
  declaration now lives at run level: live-run manifests carry a
  `gateway_prompt_cache_key` block with the instance's actual base (see
  the run-level declaration), and the LangMem arm's text is reduced to a
  reference to it. No protocol bump (action protocol stayed v8 at
  that point): this entry
  is a retrospective record of already-shipped 846c799 plus a declaration;
  a bump now would change no bytes but would devalue the bundles recorded
  between 846c799 and HEAD (e.g. hindsight-e1-v8) for a purely documentary
  change. The scoring contract is untouched (agent-leg keys are not
  modified, existing string keys are never overwritten), and bundles
  inside v8 remain distinguishable by `manifest.git.head` and by the new
  block.

- **Terminal status-0 memory-proxy calls make the cost incomplete:**
  a forwarded status-0 row on a memory route — the request was sent
  upstream and no answer came back (`upstream_unanswered` marker,
  `llm_unanswered_calls` counter in `harness/metering_proxy.py`), so the
  provider may have charged for usage that is never ledgered — now
  counts per arm as the `extraction_unanswered_calls` metric (the
  runner's per-arm delta of the proxy counter over memory routes; the
  `/runner/` agent leg is excluded, since `cost_complete` is about
  memory cost) and flips the arm to `cost_complete=false` /
  `*_incomplete` in `harness/run_summary.py`. Bundles without the metric
  fall back to scanning the arm's own proxy ledger (`mem0_proxy`,
  `ledgermind_core_proxy`, `langmem_proxy`, per-family
  `claude-mem-*`/`graphiti-*`; the shared `provider_proxy` is the agent
  leg and is never attributed); with no attributable ledger the count
  is unknown (`null`), not clean. Route refusals
  (`rejected_auth`/`rejected_stream`), absorbed 429/502/503/504 retries
  (pending rows never carry status 0) and deadline-before-send attempts
  never count. This supersedes the older "such rows change no
  completeness flag" declarations (LangMem arm text, README), which are
  updated to the new rule; summary schema v2 → v3 (new
  `unanswered_proxy_calls` row field).

- **Bundle digests in a published registry:** `harness/bundle_digest.py`
  and `tools/bundle_digest.py` (publish/verify) record SHA-256 digests of
  each arm bundle's four files (raw bytes) plus an integral digest over
  the sorted `<file> <hex>` lines in `docs/bundle-digests.json`.
  Publishing is append-only (`--replace` supersedes deliberately).
  `tools/audit_bundle.py --verify-digest` fails a bundle whose files no
  longer match its entry; a missing entry is a `warn:` line only, and
  the audit without the flag is unchanged. This closes the audit's own
  declared gap ("a bundle rewritten consistently in every file
  passes") with the cheapest external anchor — no signatures. Honest
  frame, stated in the registry note and
  `docs/EVALUATION_INTEGRITY.md`: the cycle1 baseline digests were
  computed post-hoc from the on-disk bundles (2026-12-13), so a digest
  proves the files unchanged since publication, not since the run.
  Proxy ledgers are outside v1 scope (they live outside the arm bundle;
  the shared `provider_proxy` is not attributable to one arm).

- **Graphiti: per-family counters for dropped edge data; embedding width
  checked at start:** graphiti-core logs and goes on past several losses, and
  drops an edge with an empty fact without a log line. The arm counts them per
  family, in each family's stage rows, and sums them over the families into
  `memory_extraction`: `edge_timestamp_failures` (a failed per-edge timestamp
  extraction), `edge_date_parse_failures` (an unparseable `valid_at` or
  `invalid_at` from the LLM, including the drops graphiti-core logs at DEBUG,
  which a logger filter counts and keeps out of the handlers in the shipped
  logger setup), `edges_dropped` (an edge with an empty entity name or an
  unknown node) and `edges_dropped_empty_fact` (an edge with an empty fact,
  counted from the edge-extraction answer by a wrapper on the LLM client, which
  passes the answer on unchanged; the arm refuses to start if Graphiti routes
  prompts past that client). Drops with no family in context count at arm level
  as `*_unattributed` (expected 0). These are data-quality counters; they never
  fail a family. Before any ingest, each family makes one embedding request and
  its raw vectors must be `embedding.dimensions` (2048) wide; graphiti-core
  would otherwise keep a silently cut prefix, so a mismatch in any family stops
  the run. The start probe is counted in the first stage row, so the stage rows
  sum to the family's metered total. The default `mcp_server.root` is the
  memroi-env checkout (`GRAPHITI_MCP_ROOT` overrides it; `env.sh` exports it),
  and the pinned-digest test runs when `GRAPHITI_MCP_ROOT` is set or the
  default checkout is present. The manifest and `docs/GRAPHITI.md` declare
  temperature null, graphiti-core's `max_tokens` (16384 for edge extraction,
  4096 for node deduplication and every other call), the retry layers (the
  benchmark route retries 429 and 502/503/504 on the LLM leg only; the OpenAI
  SDK retries 408, 409, 429 and 5xx twice; graphiti-core's tenacity retries its
  rate-limit, empty-response and JSON errors, not the SDK's 5xx errors), the
  levels of the two graphiti-core loggers the arm changes, synchronous ingest
  in place of the MCP server's background queue, and that the injection budget
  does not apply to graphiti.

- **Agent and judge calls retry transient HTTP failures exponentially;
  protocol v8:** the Hindsight E1-P1 probe died on v7 within four seconds
  of provider overload (three HTTP 429 attempts, pauses 1 s and 2 s, then
  `provider_error`): a rate-limit window is a minute long, and the old
  «3 attempts in ~4 s» policy never outlived it. A provider storm is the
  benchmark's problem, not the memory arm's, so
  `OpenAICompatibleChatProvider` now retries a transient HTTP failure
  (429/502/503/504, one shared counter) up to 7 times inside the same
  logical call (8 attempts total), on both the agent path (`act`) and the
  judge path (`complete_json`), with exponential backoff from a 1 s base
  (nominal pauses 1, 2, 4, 8, 16, 32, 64 s, capped at 64 s) and equal
  jitter (`nominal/2 + uniform(0, nominal/2)`, so pauses never collapse
  to zero and twelve workers do not wake in lockstep; the jitter source
  is the interpreter's `random.uniform`, never seeded here — tests
  inject a deterministic stub). A valid `Retry-After` is honoured
  exactly as sent, never jittered, capped at 64 s; a negative or
  non-finite header value is invalid and falls back to the backoff
  (the metering proxy's pattern), as does an unparseable one. The
  no-response policy keeps its own counter and limit (2 retries, same
  backoff now with jitter: a hung attempt already cost its `timeout_s`
  wait); both sleep classes share a combined cap of 8 absorbed retries
  per logical call, and the one-shot reasoning-400 and length×4
  retries (no pause) stay outside it. Context-length rejections stay
  terminal and win over every retry; other 5xx and an answered but
  unparseable body are never retried. Each absorbed transient attempt
  is booked like a no-response one: a `failed` row in `calls.jsonl`
  with `transient_retry`, `retry_attempt` and `retry_delay_s`,
  `transient_retries` on the eventual `ok` row, and
  `metrics.transient_retries` counting absorbed attempts only (the
  terminal exhausted attempt carries no marker); the judge books its
  absorbed transient retries as a diagnostic counter on the provider
  and on `LiveSemanticJudge`. The budget guard still takes exactly one
  slot per logical call, the quota limiter still draws on every
  attempt, and cost still settles once over answered attempts only.
  The metering proxy still does not retry rate-limited runner calls —
  no double retry. Because the harness contract changed, the protocol
  was bumped 7 → 8 at that point (`ACTION_PROTOCOL_VERSION`/
  `AGENT_PROTOCOL_VERSION` 8, history `...-v8`): the verifier then
  accepted {4, 5, 6, 7, 8}, rubric v3 was valid under v5+, and
  canonical v4/v5/v6/v7 bundles verified exactly as before (the
  current protocol is v9, and the verifier accepts v4–v9). Arms are
  re-run on v8 separately; defective v7
  bundles (E1-P1) stay as evidence. This follows the bump rule in
  `GOVERNANCE.md`.

- **Broken probes are counted apart:** a probe whose trace ended on
  `memory_error`, `provider_error` or `budget_exceeded` (the benchmark's own
  budget guard stopped it) is broken, not a memory failure. The run summary
  reports `probes_broken`, `probes_broken_by_reason` and `probes_broken_ids`. A
  broken arm or reference makes a comparison not comparable: each row and each
  `vs_raw_history` has a new `comparable` key. `context_overflow` stays a
  memory failure. The table marks broken arms `b`, unknown counts `?` and
  legacy field counts `l`, and explains `*`. `SUMMARY_VERSION` became 2
at that point (it was 1; the current summary version is 4).

- **Field denominator fix:** `metrics.json` now carries `fields_total`, the
  rubric fields of every probe, empty traces included. Before, field accuracy
  counted only the `field_statuses` entries, so the fields of empty traces
  (memory, provider and `context_overflow` probes) dropped out of the
  denominator, and field accuracy was overstated for those arms. Probe
  denominators are unchanged. The legacy-mini golden hashes of `metrics.json`
  moved for this key only.

- **Termination cross-check:** `verify_action_bundle` requires
  `metrics.termination_reasons` to equal the probes' `termination_reason` in
  order whenever the list is present, and requires the list from protocol v5
  on; `tools/audit_bundle.py` reports it through the rescore. A single edited,
  deleted or reordered list fails the audit. A bundle rewritten consistently in
  every file (for example, downgraded to protocol v4 without the list) cannot
  be told from a genuine one by the bundle alone: it passes with a legacy
  warning and its broken count shows as unknown; catching it needs an external
  anchor, such as bundle digests recorded where the results are published. A
  bundle that fails its layout check still reports its broken-probe and cost
  warnings when `metrics.json` is readable.

- **Legacy metrics:** metrics written by code before commit 3978ea9
  (2026-12-08) have no `termination_reasons`; their broken count is unknown
  (`?`, `null`), not zero, and does not block a comparison. Metrics without
  `fields_total` take the field count from `field_statuses` (marked `l`), and
  the audit warns with the number of fields they leave out when that number is
  not zero. Deleting `fields_total` is therefore not blocked, only warned and
  marked.

- **claude-mem observer output cap 16384 (was the product default 4096):** a
  reply cut at the cap keeps only its complete blocks and loses the unfinished
  tail; claude-mem's own log advises raising
  `CLAUDE_MEM_OBSERVER_MAX_OUTPUT_TOKENS` when it repeats. The cap is
  `llm.max_output_tokens` in `configs/claude_mem.json` (16384, the ceiling
  LedgerMind's memory route uses). It reaches the worker as
  `CLAUDE_MEM_OBSERVER_MAX_OUTPUT_TOKENS`, which overrides the settings file.
  The same cap also limits claude-mem's field compression calls
  (`CLAUDE_MEM_FIELD_CONDENSE_ENABLED`, `true` by default).
  The manifest declares it; the docs give the vendor line references.

- **ReMe Auto Dream: per-stage dreams, failed summaries, deferred paths:** the
  harness dreamed each transcript day once for the whole family run. A probe
  that cut a day in two left the later stage's notes for that day out of its
  dream, unless the later stage also wrote the next day: that day's dream scans
  the day before it too. The product's `auto_dream` re-processes a daily file
  whose mtime changed since its checkpoint, so the dedupe is now per stage. Each
  day with a captured round in a stage dreams once, in ascending day order, at
  that stage's barrier, before the probe. Related fixes and counts:
  - a day whose rounds are all incomplete, or whose capture failed, no longer
    dreams: the product had no notes to extract, but the barrier still waited;
  - a dream whose summary starts with "AutoDream failed" exits 0 with the
    product's answer; it now counts in `dream_failures`, and the run goes on;
  - a dream whose answer has no summary title is a job error: an exception text
    such as "RuntimeError: msg <- ValueError: x", or an empty answer. A step
    that raises before the finish step leaves its changed paths uncheckpointed,
    so a later dream resends them. The run counts it in `dream_failures` and
    `dream_job_errors` and goes on; before this fix it was not counted as a
    failure;
  - one run extracts at most `max_units` (default 5) units. Changed paths the
    run did not process are counted in `dream_deferred_paths`: not processed per
    run, so the paths of a failed batch count too. `dream_runs_deferred` counts
    the runs that deferred some. The ReMe aggregate in the runner carries these
    with `dream_runs`, `dream_failures` and `dream_job_errors`;
  - the product packs at most 60000 characters of each daily file (the body
    after front matter) into the dream prompt and drops the tail, so the end of
    a longer file does not reach the dream. `dream_files_over_cap` counts the
    day-D daily files over that cap, per dream, whether or not the product
    resends them; `dream_max_file_chars` is the largest body of a day-D file,
    measured before each dream, over the run.
    The count strips one leading front matter block without a YAML parser. The
    product strips only blocks that parse as YAML and keeps any other block in
    the body, so the two differ by the size of such blocks.
  `REME_DREAM_DEVIATION` declares the rules. ReMe runs made before these fixes
  must be rerun, all 12 families: P2 can change wherever a stage-2 capture
  lands on a day already dreamed, and the new counters exist only in new runs.

- **Families with implausible recorded times go on logical clocks; protocol
  v7:** five corpus families (E1, E2, I1, K2, R2) carry recorded timestamps
  that cannot be conversation times: over 80% of their adjacent pairs step
  by ~1 microsecond (I1, K2, E2 and R2 share one storage session and a
  single start time, spanning at most 0.151 ms over 126-163 messages; E1's
  first 87 messages step by ~1 microsecond before real-looking times
  resume). The pattern is consistent with bulk storage/export write times
  rather than conversation times — an inference from the data (the shared
  session id encodes the conversation start hours earlier), not verified
  against the source system. The harness now judges each family as a whole
  over its full message sequence: when strictly more than half of the
  adjacent pairs with both ends parsed step by strictly less than 10 ms
  (``family_uses_logical_clock``), recorded times are dropped for the
  entire family and every arm uses its existing no-time fallback (Codex
  transcript logical ticks, Graphiti's logical epoch, the baselines simply
  show no time). No corpus data file changes. The decision and the
  per-family statistics are declared in every v7 manifest under
  ``timestamp_clock``. Because arm inputs change (10 of 24 probes lose
  their recorded times), the protocol was bumped 6 → 7 at that point
  (``ACTION_PROTOCOL_VERSION``/``AGENT_PROTOCOL_VERSION`` 7, history
  `...-v7`): the verifier then accepted {4, 5, 6, 7}, rubric v3 was
  valid under v5+, and canonical v4/v5/v6 bundles verified exactly as
  before (the current protocol is v9, and the verifier accepts
  v4–v9). The closed
  v6 cycle1 bundles stay as evidence; the affected families are re-run on
  v7.

- **Letta probe path: harness-side deterministic MemFS search:** `recall`
  no longer ignores the query — after the unchanged core projection it
  lexically searches every `.md` blob at the same committed HEAD (deferred
  directories and `skills/**` included, no LLM, no tools for the probe),
  ranks hits by distinct matched terms, frequency, then path, and appends
  matched bodies through the existing `pack_complete_context`. Declared as
  `LETTA_PROBE_DEVIATION` / `core_projection_plus_harness_memfs_search`:
  deferred bodies now enter by search, not by the core projection.

- **Letta: agent-trajectory 0.5.0 in the dream environment:** the vendor's
  native Python package `agent-trajectory` 0.5.0 (wheel sha256
  `8f2157954731f07b9156d05b63ba21a494c6110ee841d2afa5893f10036aa194`, pinned
  in `configs/letta.json`) is mounted read-only at `/opt/memroi/trajectory` in
  each dream container, with `PYTHONPATH` set for the dream only. The vendored
  dream prompt uses the package when it imports; the pinned image ships only
  the JS build `@letta-ai/trajectory` 0.2.0. Whether the dream uses the package
  is the dream's own choice. A family refuses to start when the wheel is
  missing or its sha256 differs. The probe injection does not include the
  `<available_skills>` list that Letta Code adds to the system prompt.

- **Supermemory: fixed stage window; one Stop per turn; vendor knobs for one
  shared server:** Supermemory 0.0.9 exposes no completion signal for its
  memory agent (no `dreamingStatus` in the v5 GET; `status=done` precedes the
  memory agent), so each stage is probed a fixed `stage_deadline_s` (1800 s)
  after its last Stop, whatever the status says. The barrier used to wait for
  "dreaming" and for a ready document; both are gone. The window polls the
  family's session document (`GET .../document/{id}?include=memories`) every
  `poll_interval_s` and holds to its end; `barrier_timeout_s` caps it. The
  status of the first answered read at or after the window's end is the
  stage's product result: `documents_done`, `documents_failed` or
  `documents_unfinished` (any other status). The probe reads whatever memory
  exists. Every poll first checks that the server process is alive; a dead
  process fails the family at once. A read that fails with the server alive
  (timeout, connection error, 5xx, unreadable body or no `system.status`) is
  counted in `status_poll_failures` and the next poll reads again; inside the
  window such failures never fail the family. An empty `system.status` is
  unreadable too: the plugin accepts only its listed statuses
  (codex-supermemory 1.2.1, `dist/hooks/flush.js` ~6817), and none is empty.
  The end-of-window read must answer: it is retried every poll for at most
  120 s (`FINAL_READ_GRACE_S`) after the window's end, and if no read answers
  within that time with the server alive, the family fails. The last attempt
  may wait one read timeout (`status_timeout_s`, 30 s by default), so the
  barrier ends at the latest at the window's end + 120 s + one read timeout.
  A refused status (401/403), a document missing after a saved Stop (404), any
  other answer outside 2xx and 5xx (a 4xx, or a redirect the client did not
  follow) fail the family at once; so does a hook process that exits
  non-zero or times out (a harness safety net: flush.js always exits 0, so its
  own failures show up as unsaved rows).
  Each Codex turn fires one Stop (the plugin's 25 s POST, no retry inside the
  plugin). The plugin moves its cursor only on an accepted POST, so a missed
  delta is resent by the next Stop; at the end of a stage one extra Stop of
  the same turn runs only when the last delta is still unsaved, and a POST
  that stays unsaved after it fails the family. `capture_missing` counts every
  Stop whose delta was not delivered, including a delta the next Stop
  recovered. An empty delta (all `<private>`) is normal. `stop_attempts` is
  removed. The
  probe's UserPromptSubmit has a 75 s harness timeout
  (`user_prompt_hook_timeout_s`), above the plugin's own 60 s recall timeout.
  The recall block's hint to call the plugin's `search_memory` MCP tool is
  declared: the agent has no MCP tools. All families share one server, so
  `server.ingest_concurrency` (12, `SUPERMEMORY_INGEST_CONCURRENCY`) and
  `server.embedding_ram_limit` (`"2gb"`, `SUPERMEMORY_EMBEDDING_RAM_LIMIT`) are
  set; both are optional, and an absent key keeps the vendor default (2 and
  1gb). The vendor defaults are sized for one user; 12 families share this
  server, and a server per family does not fit RAM. The server's own startup
  log names the RAM setting. The slot timeout (45 min), the embedding pool and
  the embedding model keep their vendor defaults.

- **Proxy: 502, 503 and 504 retried on the LLM leg of opted-in routes:**
  routes with `retry_rate_limited` retry an upstream overload three times on
  fixed pauses of 2, 5 and 15 s, within the route timeout. The flag is set on
  the memory servers cognee, honcho, hindsight, letta, reme, supermemory and
  memobase, and on the runner's memory routes of ledgermind-core, mem0,
  graphiti and claude-mem. The runner's agent and judge calls do not set it:
  their client already retries transient provider errors (commit 3130f97).
  Retries are counted apart as `upstream_overload_retries` (metric:
  `extraction_upstream_overload_retries`), so a retry that succeeds is not a
  failure. A call that still fails is counted once, as before. Without the
  flag, 502 to 504 pass through unchanged.

- **claude-mem replay paced to its observer; its checks fail closed:**
  claude-mem drops observer inputs beyond 128 per session or 1024 in all
  and expires unclaimed ones after five minutes, but the replay fired them
  back to back. Before each `PostToolUse` and `Stop` the adapter now waits
  until `queueDepth` is at most `observer_backlog_max` (4;
  `observer_backlog_timeout_s` 600 s, outside `barrier_timeout_s`). The family
  metrics carry `backpressure_wait_s` and `backlog_peak` (the highest polled
  `queueDepth`). Four loss counters (discarded, expired, evicted parked,
  skipped on a full buffer) fail a stage on growth. A non-empty
  `abandonedStallSessions` list fails the stage barrier at once, naming the
  sessions; the pacing gate releases its wait instead (next entry). An
  unreadable status or database, a missing database, or a field in another
  shape is an error, not a skipped check. The probe checks `/api/health` before
  and after its hook.
  The route no longer rewrites claude-mem's requests to the run's effort, so
  its retry with reasoning disabled is not turned back into `minimal`; the
  run's effort reaches the first call through claude-mem's own settings, and
  the egress ledger does not record it yet. `CLAUDE_MEM_AUTO_UPDATE=false` pins
  the version for the run. The manifest declares the pacing, the auto-update
  setting and the two hooks that are not replayed (`PostCompact`,
  `SubagentStart`: the corpus has one recorded compaction and one subagent
  launch). The docs now say that claude-mem replaces an over-budget
  SessionStart body with its notice (budget 10,000 characters) instead of
  cutting it.

- **claude-mem pacing gate releases on an abandoned stall session:** the
  worker lists a session in `abandonedStallSessions` when its queued input has
  no running generator and no resume pending. The next input for that session
  restarts the generator, so during the replay the gate ends its wait at once
  on a non-empty list and counts each release in `stall_releases` (family and
  aggregate). The stage barrier still fails at once on a listed session: no
  input follows the last hook, so its queue cannot drain.

- **Agent and judge calls retry no-response failures; protocol v6:** the
  memobase v5 live runs lost probes to a single hung provider request
  (`R2-P1` in v5, fields 105/110; `I2-P2` and `R1-P2` in v5r1, fields
  101/110): the client timed out at 300 s, the probe died as
  `provider_error`, and the abandoned attempt left no trace in the
  proxy ledger. A hung provider request is the benchmark's problem, not
  the memory arm's, so `OpenAICompatibleChatProvider` now retries a
  no-response failure (`TimeoutError`, or a non-HTTP `URLError`) up to
  2 times inside the same logical call (3 attempts total), on both the
  agent path (`act`) and the judge path (`complete_json`), with the
  existing exponential backoff (1 s, 2 s, …, capped at 60 s). Context-
  length rejections stay terminal and win over the retry; an answered
  but unparseable body (`ValueError`) is a usage error and is never
  retried. The transient-HTTP policy is unchanged: 429/502/503/504 on
  the runner route already retried (own counter, `Retry-After`
  honoured), and the proxy still does not retry rate-limited runner
  calls — no double retry. Each absorbed attempt is booked honestly: a
  `failed` row in `calls.jsonl` with `no_response_retry`,
  `retry_attempt`, `retry_delay_s` and `error_kind`
  (`timeout`/`unavailable`), `no_response_retries` on the eventual `ok`
  row, and `metrics.no_response_retries` counting absorbed attempts
  only (the terminal exhausted attempt carries no marker). `attempts`/
  `usage_attempts` still cover answered attempts only, the hung attempt
  costs $0, and the budget guard still takes exactly one slot per
  logical call. The judge exposes its absorbed retries as a diagnostic
  counter on the provider and on `LiveSemanticJudge` (judge traffic
  has no `calls.jsonl`). Because the harness contract changed, the
  protocol was bumped 5 → 6 at that point (`ACTION_PROTOCOL_VERSION`/
  `AGENT_PROTOCOL_VERSION` 6, history `...-v6`): the verifier then
  accepted {4, 5, 6}, rubric v3 was valid under v5+, and canonical
  v4/v5 bundles verified exactly as before (the current protocol is
  v9, and the verifier accepts v4–v9). Arms are re-run on v6
  separately; the
  defective v5/v5r1 bundles stay as evidence.
- **Memobase api starts with a reasoning model:** the vendor's startup LLM
  check asks for 16 tokens; the run's reasoning model spent them on reasoning
  and returned no text, so the api never started. The memory route now raises
  a request's `max_tokens` or `max_completion_tokens` below 256 to 256. In
  practice only that check is below 256; memory calls (1024) pass unchanged,
  and the raised count is in the arm's `extraction_max_tokens_floor_applied`.
  A start whose api container stops or never becomes healthy fails at once,
  with the api's last log lines in the error. The api container is kept until
  `close()` (no `--rm`), and its last 150 log lines, secrets replaced by `***`,
  are saved to `memobase-api-<run>.log` in the work directory.
- **Memobase arm fixed before its live run: redis starts, a failed buffer
  fails the family, context is asked with the query:** the stack never
  started, because redis could not read its `redis.conf`: the harness wrote
  it `0600` as uid 1000, and the redis image's entrypoint drops root to uid
  999 before redis reads it through a read-only mount. The file is now
  `0644` inside the run's work directory, which is created `0700` and must
  be owned by the harness user (any other owner is refused). Redis publishes
  no port. The redis password is in no argv the harness runs, but
  `--env-file` copies `DATABASE_URL`, `REDIS_URL`, `ACCESS_TOKEN` and
  `POSTGRES_PASSWORD` into the `api` and `db` containers' configuration,
  which `docker inspect` shows to anyone who can use the docker daemon.
  Commit d4f742b said no docker env on the host carried the password; that
  was wrong, and the module docstring now says so.
  Inserts are never retried (`limits.insert_max_retries` must be 0): the
  server is not idempotent, and a retried insert stored its blob twice.
  The buffer is checked after each insert and after the stage's
  `flush(sync=True)`. The server never reprocesses a `failed` entry: when an
  insert's LLM pass failed, and its transient-looking error was retried
  until a later insert succeeded, the failed batch stayed behind unseen and
  its messages were lost without an error. A `failed` or still-`processing`
  entry now fails the family and is counted in `buffer_failed_entries` and
  `buffer_processing_left_entries` (per buffer entry, one per ChatBlob). The
  memory route's timeout rises from 180 s to 600 s, the vendor's embedding
  timeout: a proxy must not be stricter than the product it stands in for. The
  probe's `user.context()` now carries the task's query as its one chat message.
  Without chats the server returns the newest event gists by insertion time, cut
  to the 400-token event budget, so the early events of a corpus never reached
  the probe; with chats it searches events by similarity (the server's
  `chats_str` parameter), with its default threshold of 0.2 and 180-day window.
  The upstream MCP search calls it the same way (memodb-io/memobase,
  src/mcp/src/main.py, checked 2026-12-12). The embedding of that query is
  metered and settled at the probe. Context GET retries stay (reads change no
  data). The manifest records the context mode, the retry policy and every
  deviation from a vendor default with its reason, including the SDK's 900 s
  HTTP timeout (vendor 60 s).
- **Six more memory arms show failed and cut memory calls; manifests record
  the launch:** Honcho, Supermemory, Memobase, Letta, Graphiti and claude-mem
  now report `extraction_length_truncated`, `extraction_upstream_failures`
  and `extraction_rate_limited_retries` in `memory_extraction`, as Hindsight,
  Cognee and LedgerMind already do: arm-wide route deltas from baseline0 to
  arm end. Graphiti and claude-mem run one proxy per family, so their counts
  are summed over the families, each family counted once. The arms with
  these counters also report `embedding_upstream_failures`: the metering
  proxy now counts embedding answers that are not 2xx and transport errors
  on the embedding leg (before, only successful embedding calls were
  visible). The proxy's own auth rejections are not counted, and
  `embedding_calls` and every other counter keep their meaning. ReMe keeps
  its own counters; LangMem has its own `/langmem/` route, and its route
  counters are read as the other single-proxy arms read theirs. A run
  started from the CLI writes a `launch` block into its manifests: the argv,
  the absolute path and sha256 of the `--config` overlay, `sys.executable`
  and the Python version. Bundles recorded before it have no such block and
  still pass `tools/audit_bundle.py`.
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
  extraction calls this way. The runner route (agent, judge) is unchanged:
  those clients count and retry their own 429s. LangMem's `/langmem/` route
  retries shared-quota 429 and 502/503/504 answers on the LLM leg only, and
  each SDK attempt of its chat client is a ledger row. Each absorbed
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
  transcript day in each stage that captures on it, in day order (see the
  ReMe Auto Dream entry at the top). The mem0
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
- **New arm `langmem` (LangChain LangMem 0.0.30):** the background memory
  manager (`create_memory_store_manager`, background-quickstart wiring: fixed
  `("memories",)` namespace instead of the factory's per-user template, every
  other factory argument at its shipped default) processes each finished turn
  into a LangGraph `InMemoryStore` with an embedding index on the shared
  embedder; probes read `store.search` at the shipped default limit 10 (the
  scenario `top_k=8` is not applied by this arm). Manager generations use the
  run model, temperature and `memory_reasoning_effort`, and are metered on the
  arm guard. Its LLM and embedding calls go through their own `/langmem/`
  gateway route, which rewrites two request fields (`tool_choice` on the LLM
  leg, `encoding_format` on the embedding leg), sets `memory_reasoning_effort`
  on every LLM call, and, as on every gateway route, adds the run-scoped
  `prompt_cache_key` to an LLM request that has none; each change is recorded
  per row in the route ledger and declared in the manifest. A forced
  `tool_choice` is sent as `auto`: a live probe on 2026-12-13 got HTTP 400 for
  `required` from muse-ember-1.1 at https://api.meta.ai/v1, whose error says
  only `auto` is supported (a named choice was not tested). A forced call
  answered without a tool call is re-asked up to two times, each re-ask metered
  (`required_tool_call_reasked`); still without a tool call, the round fails
  (`required_tool_call_unrecovered`). In trustcall's patch node such an answer
  ends in trustcall's `AttributeError` on `tool_call_id`, which a provider that
  honours `required` never triggers. The chat client keeps the OpenAI SDK's
  default retries; `llm_extra_attempts` is the route's LLM ledger rows minus
  the arm's generations. The route gives up min(30 s, a quarter of the client's
  timeout) before the client's timeout. A route row with upstream status 0 and
  no usage counts as a failed LLM call in `extraction_upstream_failures`, as on
  every route, and in `route_unanswered_calls`; it changes no completeness
  flag, and an SDK retry after it is a new request whose answer is metered
  while the abandoned request's cost is not. A failed generation is recovered
  only by a later success of trustcall's `extract_updates` node, which
  trustcall re-runs after an error, or by a completed rerun of the turn
  (transient errors only, up to `manager_max_retries`, 0 in the shipped
  config); a failed `patch` generation is not recovered, because trustcall
  swallows the error and the fixable call is lost. A refusal by the arm's call
  budget fails the round as `budget_exceeded` (`budget_refused_generations`);
  the call budget is 9 generations per expected manager invoke (3 × (1 + 2
  re-asks)), so re-asks do not exhaust it. Other counters:
  `failed_generations`, `recovered_generation_failures`,
  `unrecovered_generation_failures`, `required_tool_call_missing`,
  `store_put_failures`; counted, not failed: `length_truncations`,
  `empty_responses`, `empty_extractions`, `trustcall_drop_warnings`. Install
  with `pip install '.[langmem]'` (pins `langmem==0.0.30` and `openai==2.6.1`,
  checked when the arm starts); run `configs/scenarios/all-langmem.json`.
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
  the live v2/mini rubric invariants inline. No corpus data file was
  changed by that removal.
- **Declared semantic judge (`semantic-judge-v1`; introduced under
  protocol v5 / rubric v3, current protocol v9):** scenario configs may set `judge_enabled: true` (plus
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
  protocol bump (wire unchanged since v5): bundles without `hooks_file`
  are byte-identical to before and legacy v4/v5 bundles still verify.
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

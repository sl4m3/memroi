# MemROI System Architecture & Cost Profiles (`memroi-0.3`)

Quantitative ROI metrics alone do not explain *why* a memory system forgets tool output, returns stale values after a rollback, or spends 95% of total budget outside the agent prompt. This document pairs MemROI's live real-corpus results with engineering architecture profiles for every evaluated arm.

---

## Evaluation Contract & Accounting Scope

All completed runs share the identical locked parity specification (`real-v0.3-muse-ember-low`):

- **Corpus & rubric:** `data/memory-lifecycle-2026-11-22/` (`12` scenarios, `24` probes, `73` checked fields across `identity`, `knowledge_evolution`, `execution`, and `delivery`; `323` source rounds, `3,351` event rows).
- **Models & routing:** Agent loop runs `meta/muse-ember` (`reasoning_effort="low"`, `temperature=0.0`, `max_tokens=1024`); memory-side LLM calls run `meta/muse-ember` (`reasoning_effort="minimal"`, `max_tokens=2048`), pinned to `google-vertex/global` (`allow_fallbacks=false`). `mem0` uses OpenRouter `openai/text-embedding-3-small` (`1536d`), while `ledgermind`, `reme`, and `cognee` use local CUDA `nemotron-3-embed-1b-bf16` (`2048d`, `$0.00` marginal API cost).
- **Execution contract:** `agent_mode="action_loop"` (append-only CLI conversation turns, `max_action_steps=16`, `max_protocol_repairs=2`), `ingest_granularity="round"`, `top_k=8`, `injection_token_cap=4096` (`None` uncapped for `raw_history`), `scoring_mode="semantic"` (hybrid exact normalization + `SemanticJudge`, judge costs excluded from arm spend).
- **Honest evaluation policy:** External memory services run unmodified via `ServiceMeteringProxy` (`cost_scope="agent+memory"`, `memory_cost_status="proxy_metered"`). Adapters do **not** add custom chunkers, normalizers, or message filters to mask upstream limitations; per-round ingest failures are logged honestly under `ingest_health.dropped_rounds` while allowing the session to finish.
- **Primary cost breakdown:** Every system reports USD split into **Agent USD** (action-loop turns), **Memory USD** (`Memory LLM + Embedding`), **Total Model USD** (deterministic `Decimal` rate-table sum), and **Actual Billed USD** (provider-boundary spend delta recorded in `billing.json`).
- **What is excluded (wall-clock latency):** Provider-dependent wall-clock ingest/retrieve/answer times are intentionally excluded from cross-system comparison tables and rankings because end-to-end timing is governed by upstream LLM API throughput and rate-limit backoffs rather than memory architecture alone.

---

## 1. Architectural Matrix

| System (Version) | Capture Model | `role="tool"` Handling | Memory-Side LLM / Embedding | Real-Corpus Status |
| :--- | :--- | :--- | :--- | :--- |
| `no_memory` (`0.1.0`) | No-op baseline (discards all events) | Ignored | None (`$0`) | **Completed (`0/24`)** |
| `sqlite_fts5` (`0.1.0`) | Passive per-event FTS5 `unicode61` + BM25 | Preserved verbatim (`content`) | None (`$0`) | **Completed (`10/24`)** |
| `raw_history` (`0.1.0`) | Append-only full raw history | Preserved verbatim (`content`) | None (`$0`) | **Completed (`21/24`)** |
| `mem0` (`mem0ai 2.0.18`) | Native `POST /memories` (`messages`, `infer=True`) | **Silently dropped** in `parse_messages()` | `3,519,793` LLM + `629,980` emb tokens | **Completed (`12/24`)** |
| `ledgermind` (`5.4.0`) | Async `POST /rounds` (`RawRound v2`, `WAIT_MODE=stage`) | Preserved (`tool_call` + `tool_result`) | `2,343,089` LLM + `3,819` local CUDA emb calls (+ `jev-1.14` decisions) | **Completed (`24/24`)** |
| `reme` (`0.4.2.3`) | `POST /auto_memory` ReAct markdown note editor + hybrid search | Mapped to `role="user"` (`tool:<name>`) in adapter; native `tool_result` blocks stripped in `_sanitize_msg_for_save()` | `27,170,401` LLM (`2,316` calls) + `676` local CUDA emb calls | **Completed (`20/24`)** |
| `cognee` (`1.6.10`) | `POST /api/v1/remember` (repeated multipart `raw_data` fields per event, `datasetName`, synchronous `cognify`) + `POST /api/v1/recall` (`HYBRID_COMPLETION`, `onlyContext=True`) | Sent as raw `raw_data` string without role tag (`adapters/cognee.py`), indexed as separate `Data` items | `13,241,283` LLM (`4,848` calls) + `16,864` local CUDA emb calls (`21,698` chunks) | **Completed (`13/24`)** |
| `hindsight` (`1.2.3`) | *Pending audit* | *Pending audit* | *Pending audit* | Pending |
| `supermemory_local` (`0.0.9`) | *Pending audit* | *Pending audit* | *Pending audit* | Pending |

---

## 2. Real-Corpus Accuracy & Full USD Breakdown (`real-v0.3-muse-ember-low`)

All costs below reflect a complete 12-scenario / 24-probe / 73-field run on `data/memory-lifecycle-2026-11-22/` verified with `memroi verify-bundle` (`[PASS]`).

| Arm | Probes | Fields | Stale | Dropped Rounds | Agent USD | Memory USD (`LLM + Emb`) | Total Model USD | Actual Billed USD | USD / Correct Probe |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ledgermind`** (`5.4.0`) | **24/24 (100.0%)** | **73/73 (100.0%)** | `0` | `0/323` | `$0.015127` | **`$0.255135`** (`$0.255135` + `$0.000000` local, `94.4%`) | `$0.270262` | `$0.311192` | `$0.011261` |
| **`raw_history`** | **21/24 (87.5%)** | **70/73 (95.9%)** | `0` | `0/323` | `$0.343573` | `$0.000000` | `$0.343573` | `$0.333109` | `$0.016361` |
| **`reme`** (`0.4.2.3`) | **20/24 (83.3%)** | **61/73 (83.6%)** | `5` | `0/323` | `$0.017034` | **`$1.160631`** (`$1.160631` + `$0.000000` local, `98.6%`) | `$1.177666` | `$1.162022` | `$0.058883` |
| **`cognee`** (`1.6.10`) | **13/24 (54.2%)** | **52/73 (71.2%)** | `1` | `0/323` | `$0.022449` | **`$1.277354`** (`$1.277354` + `$0.000000` local, `98.3%`) | `$1.299803` | `$1.299560` | `$0.099985` |
| **`mem0`** (`2.0.18`) | **12/24 (50.0%)** | **43/73 (58.9%)** | `3` | `8/323` | `$0.011668` | **`$0.163542`** (`$0.150942` + `$0.012600`, `93.3%`) | `$0.175210` | `$0.175961` | `$0.014601` |
| **`sqlite_fts5`** | **10/24 (41.7%)** | **39/73 (53.4%)** | `6` | `0/323` | `$0.020440` | `$0.000000` | `$0.020440` | `$0.020306` | `$0.002044` |
| **`no_memory`** | **0/24 (0.0%)** | **1/73 (1.4%)** | `0` | `0/323` | `$0.004975` | `$0.000000` | `$0.004975` | `$0.004757` | `—` |
| `hindsight` (`1.2.3`) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |
| `supermemory_local` (`0.0.9`) | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending | Pending |

---

## 3. Completed System Profiles

### `no_memory` (Lower-Bound Control Baseline, `v0.1.0`)

1. **Capture Model & Wire Contract:** In-process control baseline (`adapters/no_memory.py`). `ingest()` discards all round events and `retrieve()` always returns `[]`.
2. **Storage, Indexing & Lifecycle Work:** Zero storage, zero indexing, zero memory-side LLM or embedding calls.
3. **Retrieval & Knowledge Evolution:** Returns no memory context. Probes can only be answered from system instructions, the query itself, or `"unknown"` abstention.
4. **Verified Constraints & Source-Code Evidence:** Confirms that MemROI probe prompts and `PROBE_FIELD_CONTRACTS` (`harness/schema.py`) do not leak ground-truth answers, and verifies that `ACTION_LOOP_SYSTEM_PROMPT`'s `"unknown"` abstention rule prevents hallucinated guesses from passing.
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):**
   - **Accuracy:** `0/24` probes (`0.0%`), `1/73` fields (`1.4%`) across all four families (`identity 0/6 (1/15)` — honest `"unknown"` abstention matches `I2-P1.whole_card` `"not confirmed"`, `knowledge_evolution 0/6`, `execution 0/6`, `delivery 0/6`).
   - **Errors & Reliability:** `0` stale forbidden fields, `72` incorrect fields, `0` invalid answers, `0` protocol repairs, `0/323` dropped rounds.
   - **Tokens & Cost:** `60,640` agent tokens (`97` calls, `66.3%` cache hit); **Agent USD:** `$0.004975` | **Memory USD:** `$0.000000` | **Total Model USD:** `$0.004975` | **Actual Billed USD:** `$0.004757` (`$0.114879` reference).

---

### `sqlite_fts5` (Zero-LLM Lexical Retrieval Baseline, `v0.1.0`)

1. **Capture Model & Wire Contract:** Local in-process adapter (`adapters/sqlite_fts5.py`) built on Python stdlib `sqlite3`. Every non-empty event `content` field from `ingest()` (across all roles, including `role="tool"`) is inserted verbatim into an in-memory FTS5 virtual table (`tokenize='unicode61'`).
2. **Storage, Indexing & Lifecycle Work:** Pure deterministic lexical inverted index with zero LLM calls, zero embeddings, and zero external services. Memory consumption stays minimal (`960 KB` peak single-scenario SQLite footprint on `R3`, `7.54 MB` cumulative across all 12 scenarios).
3. **Retrieval & Knowledge Evolution:** `_fts5_query()` extracts Unicode `\w+` tokens, strips English stopwords, builds a quoted `OR` query, and returns the `top_k=8` rows ranked by `bm25(docs) ASC, rowid DESC` (falling back to newest `rowid DESC` on empty match). There is **no** semantic matching, fact extraction, or supersession graph — newer values only win BM25 ties when two rows score identically.
4. **Verified Constraints & Source-Code Evidence:** Stores full event strings (`SELECT content ... ORDER BY bm25(docs) ASC, rowid DESC LIMIT ?`), so exact commands, identifiers, and error strings survive intact, whereas superseded drafts and paraphrased questions remain weak spots.
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):**
   - **Accuracy:** `10/24` probes (`41.7%`), `39/73` fields (`53.4%`). By family: `identity 2/6 (9/15)`, `knowledge_evolution 4/6 (14/18)`, `execution 1/6 (5/20)`, `delivery 3/6 (11/20)`.
   - **Errors & Reliability:** `6` stale forbidden fields, `30` incorrect fields, `1` invalid answer (`E3-P2`), `5` protocol repairs, `0/323` dropped rounds.
   - **Tokens & Cost:** `307,565` agent tokens (`98` calls, `74.9%` cache hit, `0.12x` token amplification vs `raw_history`); **Agent USD:** `$0.020440` | **Memory USD:** `$0.000000` | **Total Model USD:** `$0.020440` | **Actual Billed USD:** `$0.020306` (`$0.480278` reference, `$0.002044` / correct probe).

---

### `raw_history` (Uncapped Full-Context Upper Reference Baseline, `v0.1.0`)

1. **Capture Model & Wire Contract:** In-process reference baseline (`adapters/raw_history.py`). Appends `str(event.get("content", ""))` chronologically for every event regardless of role and returns the entire accumulated history from `retrieve()` (ignoring `top_k=8`; `injection_token_cap=None` uncapped in `harness/station.py`).
2. **Storage, Indexing & Lifecycle Work:** Zero indexing, zero compression, zero memory-side LLM or embedding cost. All cost is shifted directly onto the action agent's input context window.
3. **Retrieval & Knowledge Evolution:** Full chronological visibility gives the reasoning model every user turn, assistant reply, tool output, edit, and rollback in original sequence, enabling the model itself to resolve supersession.
4. **Verified Constraints & Source-Code Evidence:** Defines the accuracy/anti-staleness reference point in MemROI at the expense of unbounded token growth (`5.23x` amplification vs reference input baseline). Only 3 long-context needle errors remain (`K3-P1.title`, `R2-P1/P2.order`).
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):**
   - **Accuracy:** `21/24` probes (`87.5%`), `70/73` fields (`95.9%`). By family: `identity 6/6 (15/15)`, `knowledge_evolution 5/6 (17/18)`, `execution 6/6 (20/20)`, `delivery 4/6 (18/20)`.
   - **Errors & Reliability:** `0` stale forbidden fields, `3` incorrect fields, `0` invalid answers, `0` protocol repairs, `0/323` dropped rounds.
   - **Tokens & Cost:** `12,354,587` agent tokens (`97` calls, `75.6%` overall cache hit, `99.9%` on step 2+); **Agent USD:** `$0.343573` | **Memory USD:** `$0.000000` | **Total Model USD:** `$0.343573` | **Actual Billed USD:** `$0.333109` (`$9.964814` reference, `$0.016361` / correct probe).

---

### `mem0` (`mem0ai 2.0.18`, Native `messages` Contract, `infer=True`)

1. **Capture Model & Wire Contract:** Evaluated faithfully under MemROI's automatic round-capture contract via `adapters/mem0.py`: each round is posted verbatim to `POST /memories` using the documented native `messages` array (`[{"role": event["role"], "content": event["content"]}]`, default `infer=True`) without custom chunking or role stripping, and queried via `POST /search` with `top_k=8` and `filters={"user_id": ...}`. Architected primarily around conversational chatbot turns (`system` / `user` / `assistant`) rather than dense IDE/CLI execution traces.
2. **Storage, Indexing & Lifecycle Work:** Under `infer=True` (V3 Phased Batch Pipeline), Mem0 splits memory write work into a Phase 1 input embedding call, Phase 2 LLM fact extraction + candidate lookup, and Phase 3 LLM memory ADD/UPDATE/DELETE reconciliation + re-embedding. In our real-corpus run, **93.3% of total model USD (`$0.163542` of `$0.175210`) was consumed by the memory service** (`315` memory LLM calls, `645` successful + `8` failed billed embedding calls), while the action agent consumed only `6.7%` (`$0.011668`).
3. **Retrieval & Knowledge Evolution:** Retrieves flattened `memory` fact strings ranked by vector similarity. Because vector top-k lacks strict workspace-state or rollback invariants, superseded parameters still surface alongside or instead of current values (`3` stale forbidden fields: `K2-P2.scales`, `K3-P2.raf`, `R2-P2.scales`), and `knowledge_evolution` drops to `1/6` probes.
4. **Verified Constraints & Source-Code Evidence (`mem0ai 2.0.18`):**
   - **Silent `role="tool"` drop (`mem0/memory/utils.py:61-76`, `parse_messages`):** Only `system`, `user`, and `assistant` messages are formatted into the extraction buffer; all `role="tool"` events (terminal outputs, pytest logs, file reads, HTTP traces) are silently discarded before fact extraction.
   - **Single-shot 8K embedder failure before extraction (`mem0/memory/main.py:921-925`, `Memory._add_to_vector_store`):** Under `infer=True`, Phase 1 sends the entire concatenated `parsed_messages` string to `embedding_model.embed()` *before* Phase 2 LLM fact extraction. Whenever a real agent round's `user`/`assistant` payload exceeds `8,192` tokens (`openai/text-embedding-3-small`), ingestion aborts with `HTTP 400: maximum input length is 8192 tokens`.
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):**
   - **Accuracy:** `12/24` probes (`50.0%`), `43/73` fields (`58.9%`). By family: **`identity 6/6 (15/15)`** (conversational preference strength), **`execution 3/6 (11/20)`** (`role="tool"` drops + `E1`/`E2` round drops), **`delivery 2/6 (8/20)`**, **`knowledge_evolution 1/6 (9/18)`** (supersession + stale recall).
   - **Errors & Reliability:** `3` stale forbidden fields, `30` incorrect fields, `0` invalid answers, `2` protocol repairs, and **`8/323` dropped rounds** (`I1-R3`, `K2-R3`, `K2-R5`, `E1-R1`, `E2-R3`, `E2-R4`, `R2-R3`, `R2-R5`), all caused by the 8,192-token Phase 1 embedder overflow.
   - **Tokens & Cost:** `114,712` agent tokens (`99` calls, `70.6%` cache hit, `0.04x` amp) + `3,519,793` memory LLM tokens (`315` calls) + `629,980` embedding tokens (`645` ok / `8` failed); **Agent USD:** `$0.011668` | **Memory USD:** `$0.163542` (`$0.150942` LLM + `$0.012600` emb) | **Total Model USD:** `$0.175210` | **Actual Billed USD:** `$0.175961` (`$4.165315` reference, `$0.014601` / correct probe — **~8.6x total spend vs `sqlite_fts5`** for **+2 probes / +4 fields**).

### `ledgermind` (`5.4.0`)

> [!NOTE]
> **Conflict-of-interest disclosure:** LedgerMind is maintained by the MemROI author (`BUSL-1.1` local bridge + closed Rust Core). All LedgerMind runs remain subject to [`GOVERNANCE.md`](../GOVERNANCE.md) disclosure rules and were executed owner-only using 12 isolated `LocalProductHarness` instances (`scenario_concurrency=8`, `WAIT_MODE=stage`).

1. **Capture Model & Wire Contract:** Built for agentic execution histories via immutable `RawRound` ingestion (`POST /rounds`, schema v2 in `adapters/ledgermind.py`). `role="tool"` messages are preserved explicitly as paired `tool_call` and `tool_result` (with `status` success/error) alongside `user`/`assistant` `message` events. Under `MEMROI_LEDGERMIND_WAIT_MODE=stage`, rounds within each stage are submitted asynchronously and drained once (`_wait_full_ready()` via `/runtime/activity` + `/health/details`) before `POST /context/retrieve` (schema v5, `limit=8`).
2. **Storage, Indexing & Lifecycle Work:** Each isolated `LocalProductHarness` pairs local SQLite storage with `ledgermind-core` background semantic/resolution workers, local CUDA embeddings (`nemotron-3-embed-1b-bf16`, `2048d`), local cross-encoder reranking (`Qwen/Qwen3-Reranker-0.6B`), and knowledge-resolution decisions (`typesafe/jev-1.14` via `resolution_decision`). On the 323-round real corpus, memory-side OpenRouter chat calls accounted for `94.4%` of proxy-metered model USD (`$0.255135` across `823` calls / `2,343,089` tokens vs `$0.015127` for the agent across `98` calls / `273,441` tokens), while `3,819` embedding calls ran at `$0.00` marginal API cost on local CUDA.
3. **Retrieval & Knowledge Evolution:** Returns synthesized structured memory injections (`1,121`–`4,096` tokens per probe; `0.11x` agent input token amplification vs `raw_history`). Explicit supersession/resolution preserves current config parameters, rollbacks, and constraints without surfacing superseded values as current.
4. **Verified Constraints & Source-Code Evidence:**
   - **Per-scenario harness isolation required for parallel execution:** `LocalProductHarness` (`_probe_ready()` / `/health/details.full_ready`) reports daemon-global queue quiescence, and `ledgermind_local/bootstrap.py:760-793` (`_embedding_profiles_by_memory_space`) re-checks every `memory_space_id` in the local DB; running 8 concurrent scenarios on 12 isolated `LocalProductHarness` daemons avoids cross-scenario starvation.
   - **External `resolution_decision` spend vs proxy:** In this pre-proxy run (`billing.json`), `billed_key_delta_usd = $0.311192` vs proxy + agent `actual_provider_usd = $0.270262` (`+$0.040930` delta), reflecting `resolution_decision` (`openrouter.ai/api/alpha/decisions` `jev-1.14`) and `SemanticJudge` calls billed on the same key before `ServiceMeteringProxy` `/alpha/decisions` passthrough and post-billing judge isolation were added (`harness/proxy.py`, `harness/station.py`).
   - **Hardware/runtime requirements:** Requires closed `ledgermind-core` binary plus local GPU inference server (`nemotron-3-embed-1b-bf16` + `Qwen3-Reranker-0.6B`), so memory-side compute/electricity cost for local GPU inference is `$0.00` in API pricing.
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):**
   - **Accuracy:** **`24/24` probes (`100.0%`)**, **`73/73` fields (`100.0%`)**. By family: `identity 6/6 (15/15)`, `knowledge_evolution 6/6 (18/18)`, `execution 6/6 (20/20)`, `delivery 6/6 (20/20)`.
   - **Errors & Reliability:** `0` stale forbidden fields, `0` incorrect fields, `0` invalid answers, `1` protocol repair, and **`0/323` dropped rounds**.
   - **Tokens & Cost:** `273,441` agent tokens (`98` calls, `72.6%` cache hit, `0.11x` amp) + `2,343,089` memory LLM tokens (`823` calls) + `3,819` local CUDA embedding calls; **Agent USD:** `$0.015127` | **Memory USD:** `$0.255135` (`$0.255135` LLM + `$0.000000` local emb; **plus `+$0.040930` pre-patch `jev-1.14` + judge key delta outside proxy**) | **Total Model USD:** `$0.270262` | **Actual Billed USD:** `$0.311192` (`$6.007417` reference, `$0.011261` model USD / correct probe).

### `reme` (`0.4.2.3`)

1. **Capture Model & Wire Contract:** Agent-driven daily Markdown memory service (`POST /auto_memory` for ingestion, `POST /search` with `limit=8` and `min_score=0.0` for retrieval, `POST /health_check` + `/job_status` to synchronize background indexing before querying). Because `POST /search` has no `session_id` isolation parameter, parallel evaluation ran 12 isolated `workspace_dir` ReMe server instances (`scenario_concurrency=8`). In `adapters/reme.py:121-140`, non-standard roles (such as `role="tool"`) are mapped onto `role="user"` with `name="tool:<tool_name>"`.
2. **Storage, Indexing & Lifecycle Work:** Under `auto_memory_step` (`reme/steps/evolve/auto_memory.py:211-220`), ReMe invokes an AgentScope tool-calling LLM agent on every write to read, edit, update frontmatter, and write daily Markdown notes (`daily_write`, `read`, `edit`, `frontmatter_update`, `write`), followed by hybrid keyword (`keyword_index`) + local vector chunk indexing (`nemotron-3-embed-1b-bf16`, `2048d` on local CUDA). That multi-step ReAct note-editing loop burned **`2,316` memory-side LLM calls and `27,170,401` tokens (`98.6%` of total USD: `$1.160631` vs `$0.017034` for the agent)** — making ReMe **4.36x more expensive than `ledgermind`** (`$1.177666` vs `$0.270262`) and **3.43x more expensive than `raw_history`** (`$0.343573`).
3. **Retrieval & Knowledge Evolution:** Synthesized Markdown chunks deliver strong overall accuracy (`20/24` probes), matching `identity` (`6/6`, `15/15`) and retrieving clean code/test details (`E1`, `E2`). However, because daily notes accumulate narrative bullet summaries retrieved via flat chunk search (`limit=8`), late state mutations and nested next-session config overrides still fail or pull outdated drafts (`5` `stale_forbidden` fields across `K3-P1` and `R1-P2`, plus missed retrieval on `K3-P2` and `E3-P1`).
4. **Verified Constraints & Source-Code Evidence (`reme-ai 0.4.2.3`):**
   - **Native `tool_result` stripping (`reme/steps/evolve/auto_memory.py:131-147`, `_sanitize_msg_for_save`):** ReMe strips native `tool_result` content blocks so recalled files/search results are not re-saved as user facts (`adapters/reme.py` avoids triggering this only because it converts `role="tool"` into plain text under `role="user"`).
   - **No multi-tenant `session_id` filter on `POST /search` & unverified `top_k`:** Requires separate `workspace_dir` servers per concurrent scenario for clean isolation and maps `top_k` to `limit`.
   - **Token amplification inside memory writes:** Even with `meta/muse-ember` at `$0.10 / $0.004 / $0.50`, ReAct tool loops inside `auto_memory` consume ~`84K` tokens per round on average (`$30.90` at MemROI's canonical `$2.50/$10.00` reference price table).
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):**
   - **Accuracy:** `20/24` probes (`83.3%`), `61/73` fields (`83.6%`). By family: `identity 6/6 (15/15)`, `knowledge_evolution 4/6 (13/18)`, `execution 5/6 (16/20)`, `delivery 5/6 (17/20)`.
   - **Errors & Reliability:** `5` stale forbidden fields (`K3-P1.leave_delay_ms`, `K3-P1.title`, `R1-P2.next_depth/next_max_children/next_timeout_seconds`), `12` incorrect fields (`K3-P1`, `K3-P2`, `E3-P1`, `R1-P2`), `0` invalid answers, `2` protocol repairs, **`0/323` dropped rounds**.
   - **Tokens & Cost:** `342,737` agent tokens (`99` calls, `73.8%` cache hit, `0.14x` amp) + `27,170,401` memory LLM tokens (`2,316` calls) + `676` local CUDA embedding calls; **Agent USD:** `$0.017034` | **Memory USD:** `$1.160631` (`$1.160631` LLM + `$0.000000` local emb) | **Total Model USD:** `$1.177666` | **Actual Billed USD:** `$1.162022` (`$30.900834` reference, `$0.058883` / correct probe).

### `cognee` (`1.6.10`)

1. **Capture Model & Wire Contract:** Evaluated unmodified via `adapters/cognee.py`: each round is ingested chronologically via multipart `POST /api/v1/remember` (with explicit `datasetName` isolation and synchronous `cognify` graph extraction; each event `content` in the round is sent as a repeated `raw_data` form field without role prefixes so Cognee indexes them as `Data` items), and retrieved at probe time via `POST /api/v1/recall` using `HYBRID_COMPLETION` with `onlyContext=True`.
2. **Storage, Indexing & Lifecycle Work:** Synchronous knowledge-graph and vector indexing (`cognify`) runs heavy entity/relationship extraction, classification, and chunk embedding on every round — generating **`4,848` memory-side LLM calls (`13,241,283` tokens, `98.3%` of total spend: `$1.277354` vs `$0.022449` for the agent)** and **`16,864` local CUDA embedding calls (`21,698` chunks)**, making Cognee **4.81x more expensive than `ledgermind`** (`$1.299803` vs `$0.270262`) and **3.78x more expensive than `raw_history`** (`$0.343573`).
3. **Retrieval & Knowledge Evolution:** Hybrid graph + vector context retrieval handles straightforward execution and identity lookups moderately (`execution 4/6 (17/20)`, `identity 4/6 (12/15)`), but struggles when facts change or get rolled back (`knowledge_evolution 2/6 (9/18)`, `1` `stale_forbidden` field) as extracted graph entities accumulate without strict state supersession.
4. **Verified Constraints & Source-Code Evidence (`cognee 1.6.10`):**
   - **SQLite `default_user` initialization race & server isolation:** Concurrent first requests against an uninitialized SQLite-backed `cognee` server race on `users.email` uniqueness (`default_user@example.com`), and multi-scenario graph extraction under `scenario_concurrency=8` requires isolated server pools (`2` separate `DATA_ROOT`/`SYSTEM_ROOT` instances with sequential startup warmup and `datasetName` partitioning).
   - **High LLM & embedding fan-out per round:** Even with `$0.10 / $0.004 / $0.50` vertex pricing, `cognify` averages `~15` LLM calls and `~52` embedding calls per ingested round (`$28.70` at MemROI's `$2.50/$10.00` canonical reference pricing).
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):**
   - **Accuracy:** `13/24` probes (`54.2%`), `52/73` fields (`71.2%`). By family: `identity 4/6 (12/15)`, `knowledge_evolution 2/6 (9/18)`, `execution 4/6 (17/20)`, `delivery 3/6 (14/20)`. By checkpoint: `P1 7/12 (23/32)`, `P2 6/12 (29/41)`.
   - **Errors & Reliability:** `1` stale forbidden field, `21` incorrect fields, `0` invalid answers, `1` protocol repair, **`0/323` dropped rounds**.
   - **Tokens & Cost:** `457,560` agent tokens (`98` calls, `71.5%` cache hit, `0.19x` amp) + `13,241,283` memory LLM tokens (`4,848` calls) + `16,864` local CUDA embedding calls (`21,698` chunks, `0` OOM); **Agent USD:** `$0.022449` | **Memory USD:** `$1.277354` (`$1.277354` LLM + `$0.000000` local emb, `98.3%`) | **Total Model USD:** `$1.299803` | **Actual Billed USD:** `$1.299560` (`$28.700745` reference, `$0.099985` / correct probe).

---

## 4. Pending System Profiles (Real Corpus Upcoming)

Each card below will be populated immediately after its real-corpus `real-v0.3-muse-ember-low` run and upstream source audit.

---

### `hindsight` (`1.2.3`)

1. **Capture Model & Wire Contract:** *[Pending real-corpus run and upstream source audit]*
2. **Storage, Indexing & Lifecycle Work:** *[Pending real-corpus run and upstream source audit]*
3. **Retrieval & Knowledge Evolution:** *[Pending real-corpus run and upstream source audit]*
4. **Verified Constraints & Source-Code Evidence:** *[Pending real-corpus run and upstream source audit]*
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):** *[Pending]*

---

### `supermemory_local` (`0.0.9`)

1. **Capture Model & Wire Contract:** *[Pending real-corpus run and upstream source audit]*
2. **Storage, Indexing & Lifecycle Work:** *[Pending real-corpus run and upstream source audit]*
3. **Retrieval & Knowledge Evolution:** *[Pending real-corpus run and upstream source audit]*
4. **Verified Constraints & Source-Code Evidence:** *[Pending real-corpus run and upstream source audit]*
5. **Observed MemROI Impact (`real-v0.3-muse-ember-low`):** *[Pending]*

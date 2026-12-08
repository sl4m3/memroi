# MemROI v0.3.0 Technical Report: Measuring Current-State Accuracy and Full Lifecycle Cost of Agent Memory

**Author:** Stanislav (`sl4m3`)  
**Version:** `0.3.0` (`memroi-0.3`, schema v3)  
**Repository:** `memroi` (Apache-2.0 code; CC BY 4.0 real corpus & docs; CC0 1.0 synthetic suite)  
**Standard-library core:** Python 3.10+, zero mandatory runtime dependencies (`111` unit tests, `81` offline archive checks)

---

## Abstract

Agent memory systems are commonly evaluated with static question-answering or embedding similarity benchmarks that ignore two operational failure modes: **stale-state supersession** (returning outdated facts after updates or rollbacks) and **hidden lifecycle cost** (memory extraction, consolidation, and reflection calls billed outside the agent prompt boundary). **MemROI** evaluates both jointly under a single parity-enforced protocol (`memroi-0.3`). Every arm ingests identical continuous interaction histories, answers closed-schema `expected` / `forbidden` state probes without an LLM judge, and meters tokens on *both* sides of the boundary via a loopback HTTP `ServiceMeteringProxy` + Identity Firewall. On an initial live 6-system end-to-end verification (`examples/mini-15-rounds`, 6 rounds / 3 probes, `meta/muse-ember`), memory-side LLM calls represented **70.3% to 89.6%** (`$0.002198/$0.003126` to `$0.005822/$0.006500` and `$0.006884/$0.007719`) of total USD cost — confirming that agent-only token accounting omits the dominant cost driver of modern memory systems.

---

## 1. Motivation & Problem Statement

Evaluating external agent memory fairly requires solving four measurement pitfalls that distort existing leaderboards:

1. **Fragment similarity vs. state evolution:** Real work histories mutate values repeatedly (drafted -> revised -> superseded -> rolled back). A store that retrieves a plausible chunk from turn 12 while missing the superseding update on turn 90 fails current-state correctness even if embedding cosine similarity is high.
2. **LLM-as-a-judge variance and data leakage:** Subjective grading obscures stale forbidden values and couples scoring to a proprietary judge model.
3. **Unmetered memory-service work:** Agent memory frameworks run background extraction, entity graph updates, deduplication, and reranking LLMs. Counting only agent prompt tokens makes heavy extraction pipelines appear artificially cheap compared to `raw_history`.
4. **Silent configuration drift:** Comparing systems with mismatched agent reasoning effort, unpinned routes, hidden context caps, or hand-edited scripts invalidates cross-system ROI comparisons.

---

## 2. Corpus & Deterministic Scoring (`harness/schema.py`, `harness/evaluator.py`)

- **Published real lifecycle corpus (`data/memory-lifecycle-2026-11-22/`):**
  - **12 scenarios**, **24 probes**, **73 checked fields** across four groups (identity, knowledge evolution, execution, delivery), two checkpoints per scenario, **323 source rounds** (`3,351` event rows), **1,240 source messages**, **5 sessions**, minimally redacted (`tools/redact_corpus.py`, verified by `--check`) under CC BY 4.0.
- **Synthetic CI/smoke corpus (`examples/mini-15-rounds/`):**
  - CC0 1.0 synthetic 6-round / 3-probe lifecycle suite for fast CI, adapter bring-up, and live service smoke verification without licensing friction.
- **Deterministic normalization (`harness/evaluator.py`):**
  - Strictly closed `expected` and `forbidden` sets evaluated via Unicode case folding, whitespace collapse, separator normalization, and explicitly declared rubric equivalents (`closed_value` / `quantity`).
  - Stale historical values are only penalized when returned as the current applicable field value (`stale_forbidden_fields`).
- **Frozen corpus protection (`apply_field_contracts()`):**
  - Render-time field formatting hints are attached inside `public_replay()` for probes whose names under-specify format (`E2-P2`, `E3-P1`, `E3-P2`) without altering the published corpus SHA-256.

---

## 3. Protocol `memroi-0.3` Station Architecture

### 3.1 Declarative Experiment Passports (`harness/spec.py`, `harness/station.py`)

Every experiment is defined by a validated JSON `ExperimentSpec` hashed into `spec_sha256`. Cross-arm parity checks verify identical `corpus_sha256`, `rubric_sha256`, `agent_llm.model`, `agent_llm.reasoning_effort`, `execution.agent_mode` (`action_loop` / `single_shot`), and `execution.ingest_granularity` (`round` / `event`).

Each probe record in `probes.jsonl` logs `rendered_prompt_sha256`, `injection_tokens`, `steps`, `protocol_repairs`, and provider usage — including failed/repaired billed calls.

### 3.2 `ServiceMeteringProxy`, Identity Firewall & Three-Layer Accounting

External memory services route their `/chat/completions` and `/embeddings` requests through `ServiceMeteringProxy` (`harness/proxy.py`, `memroi-proxy`):

- **Identity Firewall:** Pinpoints and validates model identity, route, and embedding dimensionality at the upstream wire boundary so background services cannot silently swap models.
- **Secret isolation:** Upstream credentials stay behind the proxy boundary; proxy logs strip headers and tokens before writing `calls.jsonl`.
- **Three cost layers (`metrics.json["costs"]`):**
  1. `actual_provider_usd` — gateway-reported per-response cost where available;
  2. `model_priced_usd` — deterministic `Decimal` calculation using each profile's pinned USD/1M rate table (`agent`, `memory_llm`, `embedding`);
  3. `reference_usd` — canonical cross-model price table for normalized token comparison;
  4. Optional `billing.json` capturing cumulative key-level OpenRouter spend deltas (`harness/billing.py`).

### 3.3 Statistical Rigor, Crash Resilience & Low-Barrier Tooling

- **Multi-repeat execution (`execution.repeats`):** Setting `repeats > 1` executes isolated replicates (`rep-1`..`rep-N`), aggregates a verified outer bundle (`probes.jsonl` + `variance` statistics `mean`, sample `std`, `min`, `max`), and renders horizontal/vertical error bars in `accuracy-vs-cost.svg`.
- **Crash recovery (`--resume`):** Per-scenario atomic `checkpoint.json` persists completed scenarios, latency arrays, token counters, and key-level billing segments (`combine_key_usage_segments()`). Resumed runs skip completed scenarios and validate `spec_sha256` and adapter identity before continuing.
- **External Plug-in SDK:** Supports zero-code REST adapters via `http_generic` + `ArmSpec.adapter_options`, external Python plugins via `module:Class` or `/path/to/file.py:Class`, and boilerplate generation via `memroi scaffold-adapter <name>`.
- **Browser Workbench (`memroi ui`) & Reporting (`memroi verify-bundle`, `memroi compare`):** Self-contained offline web workstation, independent integrity/redaction verifier, and 5 SVG chart generators (`accuracy-vs-cost.svg`, `cost-breakdown.svg`, `token-breakdown.svg`, `latency-profile.svg`, `error-taxonomy.svg`).

### 3.4 Additive Action-Task Session Contour

`harness/session_action_baselines.py` and `harness/session_action_providers.py`
add a separate message-level protocol without changing the event-contour
station above. The wire alternates a compact task-JSON user message with v3
action JSON; retrieved context is injected inside `action_history` rather than
in a developer message or a JSON suffix. Scoring uses typed v2 assertions,
where `manual_review` is not a success. The three arms are `no_memory`,
`raw_history` (bounded whole-payload injection; visible `context_overflow`
instead of truncation) and a local `sqlite_fts5` baseline with whole-record
snippets and reported omissions. Runs are offline by default via a recording
provider; a live provider requires explicit flags and a pre-call budget guard.
The contract is a protocol-compatible reimplementation; no LedgerMind source is
imported, and the mini configuration is labelled `task_derived: true` as a
self-test.

---

## 4. Initial Live Smoke Verification (`results/mini-v0.3-smoke/`)

We verified six live memory services end-to-end on `examples/mini-15-rounds/` (`meta/muse-ember`, `ServiceMeteringProxy`, `Cross-arm parity: PASS`). Because `examples/mini-15-rounds` is a small 3-probe synthetic suite, **this run validates live metering correctness and adapter parity rather than full real-corpus ranking**:

| Adapter (version) | Probes | Fields | Model Total USD | Agent USD | Memory LLM + Emb USD | Memory Share of Cost | Amp vs Raw | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ledgermind` (`5.0.0`) | 3/3 | 3/3 | `$0.003126` | `$0.000928` | `$0.002198` | `70.3%` | `5.03x` | PASS |
| `cognee` (`1.6.10`) | 3/3 | 3/3 | `$0.004304` | `$0.000967` | `$0.003337` | `77.5%` | `10.34x` | PASS |
| `mem0` (`2.0.18`) | 3/3 | 3/3 | `$0.005030` | `$0.000715` | `$0.004314` | `85.8%` | `3.21x` | PASS |
| `reme` (`0.4.2.3`) | 3/3 | 3/3 | `$0.006500` | `$0.000678` | `$0.005822` | `89.6%` | `4.11x` | PASS |
| `hindsight` (`1.2.3`) | 3/3 | 3/3 | `$0.007719` | `$0.000835` | `$0.006884` | `89.2%` | `5.21x` | PASS |
| `supermemory_local` (`0.0.9`) | 1/3 | 1/3 | `$0.003825` | `$0.000940` | `$0.002885` | `75.4%` | `2.62x` | PASS |

Every bundle passes `python3 -m harness.cli verify-bundle results/mini-v0.3-smoke/arms/` (`spec_sha256`, `corpus_sha256`, `rubric_sha256`, `probes.jsonl` recomputation, metering boundary, billing structure, and zero secret leaks). Full visual charts are archived in [`results/mini-v0.3-smoke/`](../results/mini-v0.3-smoke/comparison.md).

---

## 5. Known Limitations & Conflict-of-Interest Disclosure

1. **Real-corpus live matrix pending:** Full 323-round / 24-probe multi-repeat live runs across all adapters remain pending API budget and containerized service execution (`claude_mem` additionally requires `bun`; `zep` requires binary/Docker `0.27.2`).
2. **Development set vs. held-out split:** `data/memory-lifecycle-2026-11-22/` is a public development corpus (`v0.1`–`v0.3`). An unpublished held-out evaluation split is targeted for `v1.0`.
3. **Conflict of interest:** The author maintains LedgerMind (`BUSL-1.1` local bridge + closed Rust Core). All LedgerMind evaluations must be treated under `GOVERNANCE.md` disclosure rules, and third-party reproductions of open-source systems remain essential for `v1.0` governance.

---

## 6. Path to v1.0

1. Publish reproducible multi-repeat (`repeats >= 3`) `real` corpus bundles across open-source memory systems (`no_memory`, `raw_history`, `mem0`, `cognee`, `reme`, `hindsight`, `zep`, `claude_mem`).
2. Create an uncontaminated held-out lifecycle benchmark split reviewed by external contributors.
3. Containerize one-command reproducible compose stacks for every reference adapter under `lab/`.
4. Recruit independent maintainers and publish verified third-party bundle submissions under `SUBMISSIONS.md`.

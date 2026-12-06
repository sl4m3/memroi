# Changelog

## Unreleased

- Added render-time field contracts (`apply_field_contracts()` in
  `harness/schema.py`) for `E2-P2` (`earlier_failure`), `E3-P1`, and `E3-P2`
  without mutating the published corpus.
- Added `no_memory` lower-bound control baseline (`adapters/no_memory.py`).
- Hardened `OpenAICompatibleProvider` with reasoning-block/code-fence stripping
  (`parse_json_object_response()`), `response_format: {"type": "json_object"}`
  with HTTP `400`/`422` fallback, and HTTP `429`/`5xx` retries respecting
  `Retry-After`.
- Added `ServiceMeteringProxy` with Identity Firewall (`harness/proxy.py` and
  `memroi-proxy` CLI) and wired `memory_proxy` into `harness/runner.py`
  (`cost_scope: "agent+memory"`, `memory_cost_status: "proxy_metered"`,
  `metering_point: "provider_boundary+service_proxy"`).
- Added OpenRouter key-usage billing reconciliation (`harness/billing.py`).
- Added `zep` HTTP adapter (`adapters/zep.py`) supporting Zep CE `v1` and `v2`
  plus deterministic offline fallback (`MEMROI_ZEP_MOCK=1`).
- Added `memroi` and `memroi-proxy` console script entrypoints in
  `pyproject.toml`, plus `memroi verify-bundle` and `memroi compare` (leaderboard
  Markdown + SVG reports).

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

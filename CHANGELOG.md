# Changelog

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

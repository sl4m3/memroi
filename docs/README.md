# Documentation index

Entry point: [`../README.md`](../README.md). This directory holds the
canonical details that the entry point links to.

| Document | What is canonical here | Status |
|---|---|---|
| [`EVALUATION_INTEGRITY.md`](EVALUATION_INTEGRITY.md) | Scoring, judge, broken probes, bundle digests, cache-independent pricing, comparability | Canonical for scoring/pricing |
| [`../GOVERNANCE.md`](../GOVERNANCE.md) | Target governance model: steward, tiers, disputes, sanctions | Target model — season artifacts not yet published (see its status banner) |
| [`../DATA_PROVENANCE.md`](../DATA_PROVENANCE.md) | Corpus origin, consent, digests, how files are checked | Current (corpus v5) |
| [`../REDACTION.md`](../REDACTION.md) | Redaction rules actually applied | Current |
| [`CLAUDE_MEM.md`](CLAUDE_MEM.md) | `claude_mem` arm details | Current |
| [`GRAPHITI.md`](GRAPHITI.md) | `graphiti` arm details, pins, limits | Current |
| [`LANGMEM.md`](LANGMEM.md) | `langmem` arm details, route/metering rules, failure rule | Current |
| [`SUPERMEMORY.md`](SUPERMEMORY.md) | `supermemory` arm setup (release binary + sha256 check), stage rules | Current |
| [`LOOM.md`](LOOM.md) | `loom` arm details, pins, barrier/probe rules (live gated until 1.5.0) | Current |
| [`MNEMOCORE.md`](MNEMOCORE.md) | `mnemocore` arm details, `v8.1.0` pin, read-only MCP tools, deviations | Current |
| [`KYB_JOURNAL.md`](KYB_JOURNAL.md) | `kyb_journal` arm details, `v0.10.9` source build, hooks, barrier, read-only MCP tools, deviations, defaults measured on this corpus | Current |
| [`BENCHMARK_STANDARD_IDEAS.md`](BENCHMARK_STANDARD_IDEAS.md) | Deferred axes (forgetting, scale, black-box) | Ideas parking lot, not a roadmap |
| [`bundle-digests.json`](bundle-digests.json) | Published bundle digests (134 entries, append-only; all 17 arms) | Registry data — do not edit by hand |
| [memroi/memroi-benchmark](https://huggingface.co/datasets/memroi/memroi-benchmark) (HF dataset, revision `v9-season1`) | Published runs, traces, leaderboard snapshot, manual judge audit | Published — see the root `README.md`, "Verifying and reproducing a run" |
| [`memroi/memroi-leaderboard`](https://huggingface.co/spaces/memroi/memroi-leaderboard) (HF Space) | Interactive static display of the `v9-season1` snapshot (source: [`../spaces/leaderboard/`](../spaces/leaderboard/)) | Published/display — not a source of data |

The public runs dataset
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
(revision `v9-season1`, reissued as benchmark 1.0.1) is published: 75 protocol v9 bundles (15 arms ×
5 repeats), trace archives, a leaderboard snapshot, and the manual
judge audit. Formal season artifacts (`RULES-<season>.md`,
`AUDIT_LOG.md`, a submission registry file) are **not** published yet;
where `GOVERNANCE.md` mentions them, they describe the intended model.
The digest registry now holds 134 entries (29 from the earlier cycles, 75 v9-season1 entries added 2026-12-15, 5 honcho re-run entries added 2026-12-17, 5 mnemocore entries added 2026-12-22, 5 kyb_journal entries added 2026-12-23, 5 mnemocore v8.0.0 replacement entries added 2026-12-24, 5 ledgermind 5.9.1 replacement entries added 2026-12-24 and 5 ledgermind 5.10.0 replacement entries added 2026-12-24) and covers all 17 arms.
The Space is a display of that snapshot, not a source of data.

## Version terminology

| Term | Meaning |
|---|---|
| benchmark 1.2.0 | Project version (`pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`) — minor 1.2.0 (2026-12-18: new MemROI index methodology); history: 1.0.1 (patch, 2026-12-17: Honcho arm adapter fix and re-run; v9-season1 reissued), 1.0.0 (2026-12-15: first version) |
| protocol v9 | Current bundle protocol (`ACTION_PROTOCOL_VERSION = 9`); verifier accepts v4–v9. Changed only the provider/gateway retry policy |
| wire (unchanged since v5) | Action envelope and `action_history` injection contract, unchanged since protocol v5 |
| rubric v3 | Scoring rubric version (`rubric.json`, schema 1) |
| corpus v5 | Corpus version string (`...-v5`, `schema_version` 4; `sessions.json` schema 3) |

## Root documents

[`../SECURITY.md`](../SECURITY.md) ·
[`../CONTRIBUTING.md`](../CONTRIBUTING.md) ·
[`../LICENSING.md`](../LICENSING.md) ·
[`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) ·
[`../CHANGELOG.md`](../CHANGELOG.md) ·
[`../CITATION.cff`](../CITATION.cff)

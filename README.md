# MemROI

<p align="center">
  <a href="https://huggingface.co/spaces/memroi/memroi-leaderboard">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/leaderboard-histogram-dark.png">
      <source media="(prefers-color-scheme: light)" srcset="docs/assets/leaderboard-histogram-light.png">
      <img src="docs/assets/leaderboard-histogram-light.png" alt="MemROI Index histogram: I_final across 13 memory arms with 5-repeat min-max whiskers, raw_history and no_memory reference lines, cap at -10 (default lambda=10, w=0.50)">
    </picture>
  </a>
</p>

<p align="center"><a href="https://huggingface.co/spaces/memroi/memroi-leaderboard">Open the live MemROI leaderboard →</a></p>

An open benchmark for agent memory: does it hold the **current** state
of work, and does it cost less than putting the raw history into
context?

12 memory systems and 3 baselines, 5 repeats each, on 5 real coding
sessions (110 checked fields). All 75 run bundles, traces and adapters
are public.

| Arm | Fields /110 | $/run (empty cache) | MemROI Index (λ=10) |
|---|---|---|---|
| raw_history (baseline) | 109.2 | 0.244 | 27.9 |
| claude-mem | 107.0 | 0.443 | 37.8 |
| LedgerMind | 105.4 | 0.248 | 41.3 |
| LangMem | 103.2 | 0.354 | 40.0 |
| Honcho | 92.2 | 0.288 | 24.6 |
| Hindsight | 89.6 | 0.239 | 32.2 |

The top three overlap across repeats, and at λ=20 claude-mem ranks
first. Full table, cost split and the λ slider are on the
[live leaderboard](https://huggingface.co/spaces/memroi/memroi-leaderboard).

**Disclosure:** I maintain LedgerMind, one of the arms; see
[`GOVERNANCE.md`](GOVERNANCE.md).

Status: **benchmark 1.0.1 (patch: corrected Honcho arm re-run)**, protocol v9, rubric v3,
corpus v5, 15 arms. Published runs (75 protocol v9 bundles: 15 arms ×
5 repeats), full traces, a leaderboard snapshot, and the manual judge
audit are in the public dataset
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
(revision `v9-season1`, reissued 2026-12-17 after fixing the Honcho
adapter); results are produced by gated live runs
(below). The published snapshot also has a public interactive display —
the static leaderboard Space
[`memroi/memroi-leaderboard`](https://huggingface.co/spaces/memroi/memroi-leaderboard)
(source: `spaces/leaderboard/`) — which shows that snapshot only; the
dataset above remains the source of truth. See [`SECURITY.md`](SECURITY.md),
[`CONTRIBUTING.md`](CONTRIBUTING.md), the documentation index
[`docs/README.md`](docs/README.md), and [`CITATION.cff`](CITATION.cff).

## The question

Agent memory is useful only if (a) it preserves the current applicable
state rather than an old draft, and (b) it costs less than simply
placing the raw history in context. A memory system that is accurate
but expensive, or cheap but stale, fails the question.

## Quick start (offline)

Requires Python 3.10+. The core has no third-party dependencies;
`pytest` is not part of the extras in `pyproject.toml` and is installed
separately for the test commands below.

```bash
# Offline verification (no keys, no network): the test suite drives the
# recording-mock contour on the mini fixture and the real corpus.
python3 -m pytest tests/ -q

# Offline end-to-end run of the three built-in arms on the mini fixture
# (recording mock, no keys); bundles land in out/offline-mini/<arm>/
# (out_dir and run name come from configs/offline-mini.json).
python3 tools/run_session_baselines.py --config configs/offline-mini.json

# Check the shipped data directories.
python3 tools/check_data.py
```

Launching a run is always `--config <one file>`; there are no other
runner CLI arguments.

Each arm writes `manifest.json`, `metrics.json`, `probes.jsonl`, and
`calls.jsonl` under the config's `out_dir`, labelled
`protocol: "action_task"` (protocol v9).

## Protocol and scoring

MemROI has a single runner and a single protocol, modelled on a
coding-agent (Codex-style) action loop: a system prompt, one compact
task JSON user message, then alternating assistant action JSON and
user action-result JSON messages. Memory is injected inside
`action_history` immediately after `initial_observation` — there are
no developer messages, reminder tags, or suffixes. Actions use the v3
envelope (`action`, `parameters`, `summary`); `finish` is always last
and carries all requested fields.

Terminology, to avoid mixing versions: **protocol v9** is the current
bundle protocol (`ACTION_PROTOCOL_VERSION = 9`; the verifier accepts
v4–v9) and changed only the provider/gateway retry policy; the **wire**
contract (envelope, injection point) is unchanged since v5; **rubric
v3** is the scoring rubric; **corpus v5** is the corpus version. The
benchmark version is 1.0.1 (above), unrelated to all of these.

Scoring is deterministic first: typed assertion rules
(`closed_literal` / `quantity` / `csv_set`) over recorded action
fields. The semantic judge then only reviews literally incorrect
`closed_literal` fields (after that literal pre-filter, with a real
recorded value — never `unknown`, empty, or forbidden) and can only
upgrade them; every judged result keeps the literal-only outcome next
to it. Probe-level `forbidden` values in the corpus act as a hard
guard (never sent to the judge, never correct). Measured: current-state
accuracy, agent/memory cost priced with the config's pinned rates, and
cost per correct answer relative to `raw_history`. Not measured:
open-ended prose quality, latency-as-ranking, semantic similarity of
retrieved fragments.

Canonical details — judge rules, broken probes, bundle digests,
cache-independent comparative pricing, and comparability — live in
[`docs/EVALUATION_INTEGRITY.md`](docs/EVALUATION_INTEGRITY.md) (§§1, 6;
prices/comparability §6.3). This README does not restate them.

This harness is a compatible reimplementation of the observable
LedgerMind benchmark protocol; no LedgerMind source is imported (see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

## Corpus and fixtures

Primary input: `data/memory-lifecycle-2026-11-22/` — a real
continuous-history corpus (`corpus.json` schema 4, `sessions.json`
schema 3, `rubric.json` schema 1) published with minimal redaction
under CC BY 4.0:

- **12 scenarios**, **24 probes**, **110 checked fields**
- **323 source rounds** (a round is a user-started segment plus any
  stage prelude), **1240 source messages**, **3351 event rows**,
  5 sessions

File digests are pinned in `FROZEN_HASHES`
(`tests/test_session_action_runner.py`); `python3 tools/check_data.py`
re-computes them. See [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md) and
[`REDACTION.md`](REDACTION.md).

The CC0 synthetic quick start lives in `examples/mini-15-rounds/`
(3 probes; its tasks are derived from the public rubric —
`task_derived: true` — so mini results are harness self-tests, never
accuracy claims).

## Arms

All 16 arms run under the same agent loop, model, budget guard, and
metering; only the memory differs, with two declared differences: the
`sqlite_fts5` baseline alone has a fixed 4096-token injection budget
(memory arms have no benchmark injection cap — each injects what it
delivers under its own developer limits), and tool-backed arms expose
read-only search tools during a probe while auto-inject arms recall
once per probe before the action loop.

| Arm | Kind | Install / config |
|---|---|---|
| `no_memory` | built-in, offline | — (lower-bound control, no injection) |
| `raw_history` | built-in, offline | — (whole event prefix, bounded by context window) |
| `sqlite_fts5` | built-in, offline | — (FTS5 BM25, `top_k=8`, 4096-token injection budget) |
| `mem0_oss` | external, in-process | `pip install '.[mem0]'`; `configs/mem0_oss.json` |
| `ledgermind` | external, local hooks/binary | `configs/ledgermind.json` |
| `reme` | external, local service | `configs/reme.json` |
| `hindsight` | external, local service | `configs/hindsight.json` |
| `cognee` | external, local service | `configs/cognee.json` |
| `claude_mem` | external, local worker/plugin | [`docs/CLAUDE_MEM.md`](docs/CLAUDE_MEM.md); `configs/claude_mem.json` |
| `memobase` | external, local service + SDK | `pip install '.[memobase]'`; `configs/memobase.json` |
| `honcho` | external, local service | `configs/honcho.json` |
| `letta` | external, local service | `configs/letta.json` |
| `supermemory` | external, local server/plugin | [`docs/SUPERMEMORY.md`](docs/SUPERMEMORY.md); `configs/supermemory.json` |
| `graphiti` | external, local service | `pip install '.[graphiti]'`; [`docs/GRAPHITI.md`](docs/GRAPHITI.md); `configs/graphiti.json` |
| `langmem` | external, in-process | `pip install '.[langmem]'`; [`docs/LANGMEM.md`](docs/LANGMEM.md); `configs/langmem.json` |
| `loom` | external, local service | [`docs/LOOM.md`](docs/LOOM.md); `configs/loom.json` |

Per-arm setup details and deviations from shipped behaviour are
declared in each arm's `configs/<arm>.json`, its backend module in
`harness/`, and — for the four arms with dedicated documents above —
in those documents. Deferred axes and the leaderboard model are
sketched in [`docs/BENCHMARK_STANDARD_IDEAS.md`](docs/BENCHMARK_STANDARD_IDEAS.md)
and [`GOVERNANCE.md`](GOVERNANCE.md).

## Running live

Live runs require explicit gates in a self-contained JSON config
(`mode: live`, `allow_live: true`, a model, a positive
`budget_cap_usd`, `max_calls`, a key source — `api_key_env` or
`provider_token_file` — an explicit `reasoning_effort`, and
`judge_enabled: true`). The loader rejects a live config that omits
any of these (including the judge): benchmark results are produced
with the judge in the loop (literal pre-filter first, then judge
upgrade-only on `closed_literal` — see
[`docs/EVALUATION_INTEGRITY.md`](docs/EVALUATION_INTEGRITY.md) §1).

Sixteen live scenario configs are shipped in `configs/scenarios/`:

| Config | Corpus | Arms | Budget cap |
|---|---|---|---|
| `mini.json` | `examples/mini-15-rounds/` | 6 of 16 (3 built-in + `mem0_oss`, `ledgermind`, `reme`) — live smoke | 3.0 |
| `all.json` | real corpus | 6 of 16 (same six) | 3.0 |
| `all-baselines.json` | real corpus | `no_memory`, `raw_history`, `sqlite_fts5` | 3.0 |
| `all-mem0.json` | real corpus | `mem0_oss` | 3.0 |
| `all-ledgermind.json` | real corpus | `ledgermind` | 3.0 |
| `all-reme.json` | real corpus | `reme` | 3.0 |
| `all-hindsight.json` | real corpus | `hindsight` | 3.0 |
| `all-cognee.json` | real corpus | `cognee` | 10.0 |
| `all-claude-mem.json` | real corpus | `claude_mem` | 3.0 |
| `all-memobase.json` | real corpus | `memobase` | 3.0 |
| `all-honcho.json` | real corpus | `honcho` | 10.0 |
| `all-letta.json` | real corpus | `letta` | 3.0 |
| `all-supermemory.json` | real corpus | `supermemory` | 3.0 |
| `all-graphiti.json` | real corpus | `graphiti` | 3.0 |
| `all-langmem.json` | real corpus | `langmem` | 3.0 |
| `all-loom.json` | real corpus | `loom` | 3.0 |

`mini.json` and `all.json` cover six arms, not all sixteen; the other
arms run through their per-arm configs. All sixteen declare `workers`
and `budget_cap_usd` explicitly and set `judge_enabled: true` in the
scenario file. The shipped provider preset (`configs/provider.json`)
pins the model, endpoint, and rates; the key is read from the
environment variable named by `api_key_env` (`MODEL_API_KEY`) or from
the file named by `provider_token_file`, and is never written to a
bundle. Offline mock runs construct no network client. Set
`repeats: <n>` to run a configuration n times (pass^k / pass@k are
reported per arm; the budget cap applies per repeat).

Machine-specific values in shipped configs are placeholders such as
`${MEMROI_SECRETS_DIR:-...}`: the environment variable wins when set,
otherwise the default after `:-` is used. That default is a path on
the original author's machine and will not work elsewhere — set
`MEMROI_SECRETS_DIR` (or copy `.env.example` to a git-ignored `.env`
and load it) with your own locations. Token values belong in those
token files or key variables, never in a tracked file.

## Verifying and reproducing a run

Published bundles are in the public dataset
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
(revision `v9-season1`); everything needed to check a run is in the
bundle itself:

```bash
# 0. Download the published dataset (or use huggingface_hub's hf CLI).
hf download memroi/memroi-benchmark --repo-type dataset \
  --revision v9-season1 --local-dir memroi-runs

# Trace archives match their published checksums.
cd memroi-runs && sha256sum -c SHA256SUMS && cd ..

# 1. The files match the published registry digest (109 entries in
#    docs/bundle-digests.json; v9-season1 bundles are under
#    runs/protocol-v9/<out_dir>/<run>/<arm>).
python3 tools/bundle_digest.py verify <bundle>

# 2. The score follows from the evidence: replays every probe and
#    re-scores it against the rubric, re-applying stored judge verdicts.
python3 tools/audit_bundle.py [--data-dir data/memory-lifecycle-2026-11-22] \
  [--verify-digest] <bundle>

# 3. Per-probe recorded values and field statuses in the bundle.
jq -c '{probe_id, evaluation: {recorded_values: .evaluation.recorded_values, field_statuses: .evaluation.field_statuses}}' \
  <bundle>/probes.jsonl

# 4. Cross-arm summary (accuracy, cost, cost per correct answer).
python3 tools/summarize_run.py <out_dir>/<run>
```

The audit exits non-zero if the probe set, any re-derived evaluation
key, judge aggregate, token total, `fields_total`, or data digest does
not re-derive; it never calls a provider. (Bundle layout checks alone
are not provenance — see the registry discussion in
[`docs/EVALUATION_INTEGRITY.md`](docs/EVALUATION_INTEGRITY.md) §6.2.)

Published layout in `memroi/memroi-benchmark` (revision `v9-season1`):
`runs/protocol-v9/<out_dir>/<run>/<arm>/` — the 75 arm bundles
(15 arms × 5 repeats; each holds `manifest.json`, `metrics.json`,
`probes.jsonl`, `calls.jsonl`); `traces/protocol-v9/<out_dir>.tar.zst`
— full run/work-directory archives with their SHA-256 checksums in
`SHA256SUMS`; `leaderboard/` — the leaderboard snapshot
(`leaderboard.csv`, `leaderboard.json`, `manual_judge_audit_summary.json`);
and `analysis/` — the manual judge audit sidecars. The digest
registry in `docs/bundle-digests.json` (109 entries, append-only) is
the anchor tying published bundles to this repository.

Boundary: the interactive display of the snapshot is a static Space,
[`memroi/memroi-leaderboard`](https://huggingface.co/spaces/memroi/memroi-leaderboard)
(source: `spaces/leaderboard/`); it shows the published revision only
and never recomputes results — the dataset
[`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
remains the source of truth. The formal season artifacts
(`RULES-<season>.md`, `AUDIT_LOG.md`, a submission registry file) are
still **not published** — they remain the target model in
[`GOVERNANCE.md`](GOVERNANCE.md). The dataset and the leaderboard
snapshot above are published.

## Full-cycle driver

`tools/run_cycle.py` runs one complete live cycle: 14 sequential
per-arm invocations (16 arms) with a $3.0 budget cap per invocation
(effective configs are generated by the driver; shipped configs are
never modified), gates G1–G7 after each invocation, and
stop-on-first-failure. Options: `--dry-run`, `--preflight-only`,
`--resume`. FalkorDB (for `graphiti`) is **not** started by the
driver — bring it up first with the command in
[`docs/GRAPHITI.md`](docs/GRAPHITI.md); the driver only probes it.

```bash
python3 tools/run_cycle.py --dry-run
python3 tools/run_cycle.py --preflight-only
python3 tools/run_cycle.py --resume
```

State lives under the runs root (`_cycle-<label>-state/`); an existing
`out_dir` is never overwritten.

## Hooks

A scenario config may reference a hook registry with `hooks_file`
(resolved like `provider_file`, read only from the scenario overlay):
external subprocess commands (`shell=False`, repo-root `cwd`, an
allowlist environment without provider secrets), one JSON payload on
stdin and one JSON decision on stdout per invocation. Events:
`session_start`, `memory_recalled`, `pre_tool_call`, `post_tool_call`,
`provider_error`, `session_end`. Only `pre_tool_call` may
`allow`/`block` (fail-closed by default there; observe events always
fail open); there is no `modify` and no `additional_context` — without
`hooks_file` the wire/format is unchanged and bundles are
byte-identical. Hook scripts are trusted operator code; no sandbox is
promised. The committed default `configs/hooks.json` is an empty
registry and no shipped scenario uses hooks. Contract, event table,
and a verified minimal example:
[`examples/hooks/README.md`](examples/hooks/README.md);
dispatcher: `harness/hooks.py`.

## Repository map

- `harness/session_action_baselines.py` — protocol, simulator,
  scoring, metrics, bundles, verifier.
- `harness/<arm>_backend.py` — the thirteen external memory arms (plus
  `*_server.py` helpers for out-of-process arms);
  `harness/session_action_judge.py` — semantic judge;
  `harness/session_action_providers.py` — recording mock and live
  providers, budget guard, quota limiter.
- `tools/run_session_baselines.py` — the runner (`--config` only);
  `tools/run_cycle.py` — full-cycle driver (above);
  `tools/audit_bundle.py`, `tools/bundle_digest.py`,
  `tools/summarize_run.py`, `tools/check_data.py` — verification.
- `configs/` — provider preset, scenario configs (table above), and
  per-arm sidecar templates (`configs/<arm>.json`).
- `data/`, `examples/` — real and synthetic fixtures.
- `docs/` — canonical details; start at [`docs/README.md`](docs/README.md).
- `spaces/leaderboard/` — static source of the public leaderboard Space
  [`memroi/memroi-leaderboard`](https://huggingface.co/spaces/memroi/memroi-leaderboard)
  (display of the published snapshot in `memroi/memroi-benchmark`).

## Limitations

- The real corpus is a development set, not held out; consent is
  documented by the author, without independent privacy review.
  `tools/heldout_commit.py` supports committing to a private held-out
  set; none is published yet.
- Gold labels were written by one reviewer. `tools/gold_review.py`
  produces a blind sheet for an independent second review; no second
  review is published yet.
- The judge defaults to the agent's own model. Its effect is bounded
  (upgrades only, literal matching strictly as a pre-filter) and
  auditable with `tools/judge_audit.py`; publish its agreement with a
  human next to any judged result.
- Plugins receive each message's real recorded time, except families
  declared on logical clocks (see
  [`docs/EVALUATION_INTEGRITY.md`](docs/EVALUATION_INTEGRITY.md) §5).
  mem0 OSS `add()` takes no timestamp, so the `mem0_oss` arm stores
  messages at ingest time.
- A single run is one sample; report `repeats` with pass^k for claims
  about reliability.
- Offline fixture results are self-tests (`self_test: true` /
  `task_derived: true` where applicable), not model evaluations.
- A leaderboard snapshot (5 repeats per arm) is published in
  [`memroi/memroi-benchmark`](https://huggingface.co/datasets/memroi/memroi-benchmark)
  under `leaderboard/` (revision `v9-season1`); the leaderboard Space
  displays that published snapshot only, never new results. Formal
  season governance and season artifacts remain the target model in
  [`GOVERNANCE.md`](GOVERNANCE.md). Deferred divisions
  (forgetting/privacy, scale/latency, black-box systems) are sketched
  in [`docs/BENCHMARK_STANDARD_IDEAS.md`](docs/BENCHMARK_STANDARD_IDEAS.md).
- `total_usd` is agent-side cost; memory-side service cost is not
  claimed for the built-in local backends.

## Security, contributing, citation, licenses

- Security: [`SECURITY.md`](SECURITY.md) — private reporting via
  GitHub Security Advisories, and
  the NEVER-commit list for keys and secrets.
- Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md) — issue forms,
  how arms are configured as shipped, DCO sign-off.
- Citation: [`CITATION.cff`](CITATION.cff) (benchmark 1.0.1).
- Licenses: [`LICENSING.md`](LICENSING.md) and
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md); governance and
  the disclosed conflict of interest (the author also maintains
  LedgerMind, one of the arms) in [`GOVERNANCE.md`](GOVERNANCE.md).

Code Apache-2.0; docs and the real corpus CC BY 4.0; synthetic example
CC0 1.0. See [`LICENSING.md`](LICENSING.md).

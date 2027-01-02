# Evaluation integrity

How MemROI keeps a published number checkable, and what a publisher is
expected to run before making a claim.

## Contents

- [1. How an answer is scored](#1-how-an-answer-is-scored)
- [2. Repeated runs](#2-repeated-runs)
- [3. Second review of the gold labels](#3-second-review-of-the-gold-labels)
- [4. Held-out set](#4-held-out-set)
- [5. Known limits that code does not fix](#5-known-limits-that-code-does-not-fix)
- [6. Broken probes, bundle digests and comparative pricing](#6-broken-probes-bundle-digests-and-comparative-pricing)
  - [6.1 Broken probes are not memory failures](#61-broken-probes-are-not-memory-failures)
  - [6.2 Bundle digests: the external anchor](#62-bundle-digests-the-external-anchor)
  - [6.3 Automatic cache-independent comparative pricing](#63-automatic-cache-independent-comparative-pricing)

Version terminology used across the project (`README.md`,
`../GOVERNANCE.md`): **protocol v9** is the current bundle protocol
(`ACTION_PROTOCOL_VERSION = 9`; the verifier accepts v4–v9) — it changed
only the provider/gateway retry policy; the **wire** contract (action
envelope, memory injection inside `action_history`) is unchanged since
v5; **rubric v3** is the scoring rubric; **corpus v5** is the version of
`data/memory-lifecycle-2026-11-22/corpus.json`
(`3-long-history-actions-memory-necessary-v5`, `schema_version` 4;
`sessions.json` schema 3, `rubric.json` schema 1); **benchmark 1.2.0**
is the project version (`pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`).

## 1. How an answer is scored

Each probe asks for exact values (an identifier, a path, a quantity, a set
of files). Scoring happens in three layers, and each layer is recorded.

1. **Deterministic match (`canonical-v1`).** The recorded value is
   compared with the rubric's accepted values after removing
   presentation-only differences: case, Unicode compatibility forms
   (NFKC), wrapping quotes at either end (`"`, `'`, `` ` ``, `“`, `”`,
   `‘`, `’`, `«`, `»`), trailing `.,;:`, and the
   spelling of a quantity's unit (`50 pixels` = `50px`,
   `250 milliseconds` = `250ms`, `3 secs` = `3s`). The value itself is
   never relaxed: `10px` for an expected `50px` is incorrect, and so is
   `about 50px`. `quantity` and `csv_set` fields are decided here only.
2. **Semantic judge (`semantic-judge-v2`).** Only `closed_literal` fields
   that are still incorrect after step 1, with a real recorded value
   (not `unknown`, not forbidden), are sent to the judge. The judge can
   only upgrade a field to `correct`; it never downgrades one, and any
   judge failure keeps the literal status. The v2 prompt applies the
   unified manual-check standard: credit requires an accepted alias or
   the expected token to be explicitly present, with field boundaries
   (visibility is not staticness, a handler name is not immediacy) kept
   as `incorrect`.
3. **Field accuracy is the headline metric.** Literal matching in step 1 is a
   deterministic pre-filter before the semantic judge (to avoid judging exact
   matches and non-literal types), not a standalone headline score. Summaries
   and tables report only the judged field accuracy (`fields_correct /
   fields_total`); `metrics.json` still retains the per-probe breakdown and
   judge audit counters inside existing bundles.

### Using the agent's own model as the judge

The shipped configs use the agent model as the judge, because the judge
only confirms that an exact value was written in another form. That
choice must be explicit: a live config whose judge resolves to the agent
model is rejected unless it sets `judge_allow_same_model: true`, and the
manifest records `same_model_as_agent`. Setting `judge_model` to a model
from another family removes the shared-blind-spot question entirely.

### Judge audit

Before publishing judged results, have a person check the judge's calls
blind:

```
python3 tools/judge_audit.py export runs/<name>/* \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --out audit.csv --key audit.key.csv
# give audit.csv (not the key) to the reviewer; they fill human_verdict
python3 tools/judge_audit.py score audit.csv --key audit.key.csv
```

Publish the score JSON (agreement, Cohen's kappa, upgrade precision and
the disagreements) next to the results.

## 2. Repeated runs

A single run of a stochastic agent is one sample. Set `repeats: <n>` in a
scenario to run it n times. Each repeat is a complete run (memory is
rebuilt, the budget cap applies per repeat) written as `<name>-rep<i>`,
and `<out_dir>/<name>-repeats.json` reports per arm:

- pass^k: the chance that a probe passes in all of k tries (reliability);
- pass@k: the chance that it passes in at least one of k tries;
- the pass rate of each run, its mean and standard deviation;
- probes that always pass, never pass, or are flaky.

The judged and literal-only versions are both reported when they differ.
Claims about which arm is better should rest on pass^k across repeats,
not on one run.

## 3. Second review of the gold labels

The shipped labels were written by a single reviewer. An independent
second review works like this:

```
python3 tools/gold_review.py export \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json --out review.csv
# the reviewer reads the source messages named in evidence_sources and
# fills reviewer_value for each field, without seeing the rubric
python3 tools/gold_review.py score review.csv \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json
```

Every reviewer value is scored with the same deterministic matcher as
the agents. Disagreements are adjudicated by both reviewers, and any
rubric change is made in its own reviewed pull request with the
adjudication notes. Record the reviewers, the date and the agreement in
[`../DATA_PROVENANCE.md`](../DATA_PROVENANCE.md).

## 4. Held-out set

The public corpus can be trained on or tuned against. To make results
robust to that, keep a private held-out set built the same way (real
sessions, the same probe and rubric format) and commit to it before
publishing:

```
python3 tools/heldout_commit.py commit private/corpus.json \
  private/sessions.json private/rubric.json \
  --salt-file private/salt.txt --out heldout/commitment.json
```

Publish `heldout/commitment.json`; keep the files and the salt private.
Report held-out results next to public ones, and anyone given the files
and salt later can confirm them with
`heldout_commit.py verify <commitment> --salt-file <file> --dir <dir>`
(both `--salt-file` and `--dir` are required).

## 5. Known limits that code does not fix

- Retrieval mode matches each product's native read surface. Seven active
  arms (`mem0_oss`, `ledgermind`, `reme`, `hindsight`, `cognee`, `memobase`,
  `langmem`) inject memory once per probe before the action loop (with the
  probe goal as query; `memory_tools=None`). Eight tool-backed arms expose
  their own read-only agent tools (capped at
  `DEFAULT_MEMORY_TOOL_MAX_CALLS = 8` per probe, extra turns not consuming
  task `max_actions` and billed to agent/total cost, while any server-side
  search LLM/embedding calls settle into `memory_cost_usd`): `graphiti` uses
  MCP tools only (`search_memory_facts`, `search_nodes`); `claude_mem` pairs
  `SessionStart` injection with its stdio MCP search tools (`search`,
  `timeline`, `get_observations`, `dumb_search`, `get_tool_uses`); `letta`
  pairs dreamed core memory with read-only MemFS inspection tools over its
  committed git tree (`memfs_list`, `memfs_grep`, `memfs_read`); `honcho`
  pairs its `SessionStart` `<honcho-memory>` snapshot (`recall.ts`,
  unconditioned on query) with its read-only API tools (`honcho_search`,
  `honcho_get_peer_context`, `honcho_chat`; `honcho_search` by default
  searches the whole workspace — `user` and `codex` messages alike — while
  `honcho_chat` and `honcho_get_peer_context` require an explicit
  `peer_id`); and `supermemory` pairs its
  `SessionStart` + `UserPromptSubmit` hooks with read-only `search_memory`
  over local REST v5 (`POST /ns/{containerTag}/search`, unclipped results);
  and `loom` pairs its `SessionStart` primer (fresh probe session, injected
  whole) with read-only MCP tools over Streamable HTTP
  `?toolset=readonly&mode=memory` on a per-family viewer-token connection
  (every listed tool must carry `readOnlyHint`, capped at 8);
  `mnemocore` uses MCP tools only (the 3 default core read-only tools listed by
  `V3StdioMCPServer(allow_write=False, allow_export=False, time_zone=UTC)` in
  `mnemocore==9.0.0`, compact/budgeted defaults with framed plain-text `render_compact()` matching stdio `mnemocore-mcp` for every tool and caller cap at 12,000 chars, zero LLM calls, capped at 8); and `kyb_journal` uses
  MCP tools only (the five read-only tools of `kyb-server journal mcp` at
  KYB `v0.10.9`, zero LLM calls, capped at 8).
- mem0 OSS `add()` takes no timestamp, so that arm stores messages at
  ingest time. Other arms see each message's recorded time, except
  families declared on logical clocks (`family_uses_logical_clock`:
  recorded times implausible as conversation time are dropped for every
  arm, `drop_timestamps=logical_clock`, recorded in the manifest as
  `timestamp_clock`).
- No second review and no held-out set have been published yet.

## 6. Broken probes, bundle digests and comparative pricing

### 6.1 Broken probes are not memory failures

A probe is **broken** when its trace ends on one of two kinds of failure
that the memory did not cause:

- `memory_error` or `provider_error`: the memory backend raised an error (an
  ingest or search failure, for example), or the provider call failed
  (`ProviderError`). The runner replaces the probe's trace with an empty one,
  so its fail says nothing about the memory.
- `budget_exceeded`: the benchmark's own budget guard (`BudgetExceeded`)
  stopped the probe mid-run. The probe was cut short, so its fail says
  nothing about the memory either.

The runner records each probe's termination in `metrics.json`
(`termination_reasons`, in probe order), and `harness/run_summary.py` counts
the broken probes apart: `probes_broken`, the count by reason, and
`probes_broken_ids`, where the ids can be paired with the probes.

- **Why the arm is not comparable.** An arm with a broken probe has
  `comparable: false` and is marked `b` in the summary table. Its accuracy
  and cost describe a run that partly failed for reasons outside the
  memory. A comparison with `raw_history` is not comparable when either
  side has a broken probe, just as it is not — in the table's `comparable`
  flag — when either side's cost is not fully priced (`cost_complete:
  false`) or its memory calls hit a warm provider cache
  (`memory_cache_warm`). The table's `*` marks such comparisons, and its
  legend names the causes. That flag is a statement about the factual
  provider bill and the run's integrity, not about the simulated price: a
  warm cache does not by itself make the simulated price incomparable when
  the simulated block is complete (see "Automatic cache-independent
  comparative pricing" below). Rerun the
  families that contain the broken probes; the arm is comparable again once
  none are left.
- **Why the denominators do not change.** Broken runs still keep all of their
  rubric fields in `fields_total` as fails so an arm that breaks on hard
  tasks cannot look better. The broken arm is held out of comparisons,
  not scored higher.
- **Why every probe's fields count.** `fields_total` is the rubric field
  count of every probe, empty traces included. An empty trace has
  `field_statuses: {}`, so counting the `field_statuses` entries drops its
  fields from the denominator. Before `fields_total` was recorded, that
  happened to the probes of every broken arm and to every `context_overflow`
  probe (a memory failure), so the field accuracy of such an arm was
  overstated. Metrics without `fields_total` are legacy: the table marks
  their field count `l`, and the audit warns with the number of fields they
  leave out when that number is not zero.
- **Why `context_overflow` is a memory failure.** When the injected memory
  does not fit the context, the probe ends on `context_overflow`. The
  memory produced that input, so the probe is a memory failure, not a
  broken one, and the arm stays comparable.
- **Legacy metrics.** Metrics written by code before commit 3978ea9
  (2026-12-08) have no `termination_reasons`. Their broken count is unknown
  (`null` in the summary, `?` in the table), not zero. They are not counted
  as broken and do not block a comparison. Metrics without `fields_total`
  take the field count from `field_statuses` (`l` in the table); the audit
  warns about them only when empty traces leave fields out.

The bundle audit (`tools/audit_bundle.py`) does not fail a bundle for
broken probes. Their empty traces are the runner's own evidence, and the
score re-derives from them. The audit prints a `warn:` line, so a reader
sees that the bundle is valid but its arm is not comparable. The same
`warn:` form reports legacy metrics.

The audit also checks that `termination_reasons` equals the
`termination_reason` of the probe rows, in order, and that a bundle of
protocol version 5 or later (v5+ — the threshold at which the list
exists; the current protocol is v9) has the list at all. An edit that leaves the bundle inconsistent
therefore fails: a single edited, deleted or reordered list, or probe rows
that disagree with `metrics.json`.

The audit checks consistency, not provenance. A bundle rewritten consistently
in every file passes, broken-probe labels included. For example, a bundle
rewritten to protocol v4 (manifest and `calls.jsonl` changed to match, and
`termination_reasons` removed) is accepted with a legacy warning: its broken
probes show as unknown (`?`) and do not block a comparison. From the bundle
alone that cannot be told apart from a genuine legacy bundle. Catching such a
rewrite needs an external anchor, for example digests of the bundles recorded
where the results are published.

Deleting `fields_total` is not blocked either. The bundle is accepted; when
its empty traces leave fields out, the audit adds a `legacy_warnings` entry,
and the table marks the arm `l` in any case.

### 6.2 Bundle digests: the external anchor

Consistency is not provenance, so each published arm bundle also carries
SHA-256 digests in a committed registry, `docs/bundle-digests.json`: the raw
bytes of `manifest.json`, `metrics.json`, `probes.jsonl` and `calls.jsonl`,
plus one integral digest over the sorted `<file> <hex>` lines
(`harness/bundle_digest.py`, `tools/bundle_digest.py`). Because the registry
lives in git history, a bundle replaced quietly afterwards no longer matches
its published entry. Publish and check with:

```
python3 tools/bundle_digest.py publish runs/<name>/<arm>
python3 tools/bundle_digest.py verify runs/<name>/<arm>
python3 tools/audit_bundle.py --verify-digest runs/<name>/<arm>
```

Publishing is append-only: a different digest for an existing entry is
refused unless `--replace` marks the supersession deliberate. In the audit,
`--verify-digest` fails the bundle on a mismatch (exit code 1); a bundle
with no entry only gets a `warn:` line, so bundles published by other hands
are neither failed nor silently passed. Without the flag the audit behaves
exactly as before.

The honest frame: a digest proves the files unchanged since the digest was
published, not since the run. The cycle1 baseline entries were computed
post-hoc (2026-12-13) from the on-disk bundles, and the registry `note`
says so.

Registry provenance and coverage (`docs/bundle-digests.json`, 109
entries, append-only): the 29 earlier entries are the cycle1 baseline
(recorded post-hoc on 2026-12-13), cycle2 bundles (protocol v8), and
cycle3 bundles (protocol v9). On 2026-12-15, 75 further entries were
added from the published bundles of the public dataset
`memroi/memroi-benchmark` (revision `v9-season1`: protocol v9, 15 arms × 5
repeats). On 2026-12-17, 5 further honcho re-run entries
(r1–r5-2026-12-17) were added after the Honcho adapter fix; the 5 earlier
honcho entries (r1–r5-2026-12-14) remain in the append-only history.
Revision `v9-season1` was reissued as benchmark 1.0.1 (rubric/scoring
unchanged). Coverage is now all 15 arms. The manual judge audit
sidecars in the dataset (`analysis/`) are audit records, not part of
the four-file bundle digest. A digest proves the files unchanged
since publication, not since the run (the registry `note` states the
same).

Proxy ledgers are outside v1 scope: they live outside the arm
bundle, and the shared `provider_proxy` ledger is not attributable to one
arm. A digest is not a signature; it anchors the files to a public,
append-only record anyone can re-check.

### 6.3 Automatic cache-independent comparative pricing

The provider cache is content-addressed inside one account, so a
per-run `prompt_cache_key` does not isolate runs from it. The key is
present in the requests — and declared at run level in the manifest
`gateway_prompt_cache_key` block, with the key recorded per ledger
row — yet a live first extraction call still came back 9716/9765
prompt tokens cached under a fresh key. Whether a run's recorded
provider bill was discounted by an earlier run's warm cache is
therefore not something keying can assume away, and the provider's
bill cannot be the comparative price.

The comparative price is instead calculated automatically and
cache-independently when the summary is built (`summarize_run` in
`harness/run_summary.py`, summary v4, `SUMMARY_VERSION = 4`) — not
afterwards by hand and not from the provider's bill. The agent leg is
re-priced by `simulate_agent_bundle` over the bundle's recorded calls
as if the cache started empty for each run × arm × leg × model scope,
and the memory leg by `simulate_memory_chains` over the metering-proxy
ledger hash chains. Each arm row carries the result as
`total_simulated_usd` (with `total_simulated_reason` when it is
unavailable), built from three terms — the agent leg, the memory leg
and the LedgerMind decision leg (`decision_reported_usd`, the reported
decision cost recorded for that arm): `total_simulated_usd = agent +
memory + decision_reported` (the `agent_cache_cost` and
`memory_cache_cost` blocks carry `simulated_usd`, `no_cache_usd`,
`actual_usd`, `complete`, `reason`); the judge's cost enters none of
these sums. The factual provider price and the cache-hit evidence are
disclosed automatically in the same rows, next to the simulation:
`cost_usd` and `memory_cost_usd` (the booked / actual figures), and
`memory_cache` (`cached_share`, `prompt_tokens`, `cached_tokens`,
`uncached_tokens_per_call`, `warm`) with `memory_cache_warm`.

Two completeness lines must not be conflated:

- **Price comparability follows the simulation.** When the simulated
  block is complete on both sides — the agent simulation available and
  `memory_cache_cost.complete` true — `total_simulated_usd` is present
  and arms are comparable on that price (and on
  `vs_raw_history.simulated_cost_ratio`), warm cache notwithstanding.
- **`cost_complete` is a separate factual line about the provider's
  metering.** It can be `false` — for example when `metering_complete`
  is absent, which marks the memory-cost status `*_incomplete` — while
  the simulated block is complete. The runner's budget guard still
  settles on the factual provider bill, judge included, independently
  of the simulation.

The summary table's `comparable` flag is a third, distinct statement,
and it has not changed with this pricing rule: in the current code
`arm_row.comparable` still requires `cost_complete`, no broken probes
and not `memory_cache_warm`, and `vs_raw_history.comparable` requires
both sides. The table's `*` (and the `w` marker) therefore still mark
a warm-cache or incompletely metered comparison as not comparable in
that flag, even when a complete simulated price is available to
compare on; the `*` legend names the causes. Warm cache alone does not
make the simulated price incomparable — but the table's `comparable`
flag still requires a cold cache, and the factual `cost_usd` of a warm
arm remains understated.

The production full-cycle driver (`tools/run_cycle.py`) applies the
same two lines at its G6 gate: the gate passes on factual
`cost_complete` or on a complete simulated price
(`memory_cache_cost.complete` with `total_simulated_usd` present),
and the factual `cost_complete` value is recorded in its state either
way.

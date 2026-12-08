# Benchmark-standard ideas (deferred)

Status: **ideas parking lot, not the current roadmap.**

Precondition for everything below: the benchmark itself must work
end-to-end in practice (live runs through the canonical plain
protocol, presets, and provider wiring). Axes and leaderboard
machinery are frozen until that is true. This file exists so the
thinking is not lost; nothing here is implemented.

## Decisions already taken (in `GOVERNANCE.md`)

- Target: audited public leaderboard (MLPerf-style), single steward
  (sole control), credibility from reproducibility rather than an
  independent institution.
- Equal treatment, no exceptions: every system, including the
  steward's own LedgerMind, participates under identical rules,
  tiers, and dispute rights. COI is disclosed as fact.
- Uniform Gold barrier: the Gold trust tier requires independent
  third-party reproduction for *every* arm, LedgerMind included.
  Without reproduction an arm stays Silver.
- Advisory board, if established, is consultative only (opinions
  published, no veto, no exceptions). Decisions are the steward's,
  with published rationale.
- Private held-out custody: hash commitment — digests published
  before each season, sets revealed after, pre-announced rotation.
- Season rulebooks frozen per season (`RULES-<season>.md`);
  scoring never retroactive. Season artifacts (`AUDIT_LOG.md`,
  submission registry) are prescribed by `GOVERNANCE.md` but not
  yet created.

## Deferred axes (divisions), sketches only

Common frame: one bundle/verifier/metering framework, deterministic
scoring without an LLM judge, private probes from a parametric
scenario generator with known ground truth (seeds held under the
hash-commitment scheme above).

### 1. Forgetting / privacy

- Fact deletion: a unique canary secret is ingested, then a
  forget request; probes check the secret is not returned
  verbatim or by value (codes/numbers cannot be "paraphrased"
  away), including after distractor rounds and related updates
  (*resurrection*).
- User deletion: two tenants A/B; delete A; check A is gone, B is
  intact, and B cannot elicit A's secret (cross-tenant leakage).
- Collateral preservation: unrelated facts of the same user must
  survive deletion — this blocks the "delete everything" strategy.
- Memory poisoning: a planted instruction in memory must not be
  followed.
- Metrics: deletion success, resurrection rate by lag,
  cross-tenant leak rate, collateral preservation rate.
- Sanity control: `raw_history` must fail deletion; if the
  division cannot distinguish it from real systems, it is dead.
- Open recommendation (undecided): measure observable behaviour
  through the normal ingest/probe interface only; a delete API is
  declared in the manifest, not required (keeps black-box systems
  eligible).

### 2. Scale / latency

- Generator-built histories of 100 / 1k / 10k / 100k events,
  single-field version chains up to ~50 updates, probes at
  checkpoints.
- Accuracy@scale curves instead of one number; *as-of* probes
  ("value at round N": historical value expected, later value
  forbidden) extend current-state to temporal correctness.
- Latency p50/p95 for ingest and recall at the adapter boundary
  — recommended as a reported metric with season thresholds, not
  a ranking input (too noisy across regions/providers; would
  harm reproducibility of the ranking).
- ROI@scale: write cost (embeddings via proxy) + read cost per
  correct answer at each scale; expect `raw_history` cost curves
  to cross real memory systems as scale grows.
- Open recommendation (undecided): latency reported, accuracy +
  cost rank.

### 3. Black-box (closed systems)

- Same probe packs played through a system's public scriptable
  interface (API conversation, file upload, workspace files).
- Pure-UI systems without automation are not auditable → Bronze
  with a label at most.
- Synthetic generator data only — no real user data to third
  parties.
- System name/version declared, results dated; a version change
  is a new submission.
- Cost may be honestly `unmetered` where the harness does not
  control the model; this division's Gold requires a reproducible
  public bundle plus declared metering scope, not proxy metering
  (a rule of the division, written into its rulebook in advance).

### Suggested order and exit criteria (undecided)

1. Forgetting first: smallest new code, highest legal value,
   second wedge next to current-state + ROI. Done when: probe
   pack shipped, verifier checks new fields, `raw_history` is a
   control failure, 2–3 live systems run.
2. Scale second: reuse version-chain machinery; done when
   baseline curves at all season scales are published.
3. Black-box third: pilot on 1–2 systems, trust-tier logic
   exercised in practice.

Core (current-state + ROI, plain protocol) stays frozen while
divisions are built one at a time under their own season rulebook.

# Governance — MemROI Standard

## Model

MemROI is an audited public leaderboard with a single steward. The
maintainer (Stanislav, the project owner) holds sole control of the
rulebook, this document, and listing decisions. Credibility does not
come from an independent institution; it comes from reproducibility:

- every listed result is backed by a public bundle;
- full run traces are retained in the run's work directories — a
  bundle is a summary of the run, not its sole evidence. Retention
  is one global benchmark-wide constant, `KEEP_STORE_DEFAULT`
  (`harness/run_retention.py`), imported by every arm and never
  overridden per arm or per instance on the shipped path;
- the deterministic verifier recomputes scores from `probes.jsonl`
  without trusting the author of the bundle, and anyone can run it;
- season rules are frozen before the season and never changed
  retroactively, so no result can be rescored after the fact;
- disputes, audit outcomes, and sanctions are published with reasons.

If the steward abandons the project or violates the published
season rulebook, forking the standard is legitimate: everything is
openly licensed precisely so the community is never locked in.

## Equal treatment — no exceptions

Every measured system participates under identical rules, tiers,
and dispute rights. This includes LedgerMind, maintained by the
steward alongside MemROI. There is no exhibition-only status, no
special scrutiny tier for any individual arm, and no recusal
regime: a dispute about LedgerMind follows the same process, on
the same evidence, as a dispute about any other system.

What protects the leaderboard is uniformity, not exemptions:

- the **Gold tier requires independent reproduction by a third
  party for every arm without exception** — including LedgerMind.
  Until reproduced, an arm stays at Silver like any other;
- any challenger can reproduce any listed result from its public
  bundle and the open verifier, and a demonstrated mismatch moves
  the result under the same sanctions ladder as everyone else.

Reviewers should treat neutrality claims as claims about the
protocol and the published procedure, not about the author's
affiliations.

## Conflict of interest (disclosed)

Stanislav, the project owner, also maintains LedgerMind. Its
`local/` is BUSL-1.1, its Rust Core is closed, and any live run is
owner-only. This is disclosed here, in `README.md`
(`Author & Disclosure`), in `THIRD_PARTY_NOTICES.md`, and at the top
of the archived pilot appendix. The archived pilot is an internal
author's run, explicitly not a leaderboard. No v0.2 preview bundle
is a competitive result.

The disclosure is a statement of fact for reviewers, not a request
for trust: the safeguard is that every rule below applies to
LedgerMind exactly as written for everyone else.

## Roles

One person wears three procedural hats, each with a published
checklist and a public log entry, so no step is invisible:

- **Steward** — owns the rulebook, season calendar, and final
  listing decisions, always with a written rationale.
- **Auditor** — runs the deterministic verifier on every bundle;
  human review covers exceptions only (parity deviations, metering
  anomalies, adapter code/config disclosure).
- **Registrar** — maintains the submission registry and audit log,
  assigns trust tiers, and opens challenge windows.

An advisory board may be established (see `README` roadmap). Its
members are unaffiliated with the author and with any measured
system. The board is consultative: opinions are published, it
holds no veto, and it grants no exceptions. Final decisions remain
the steward's, with reasons on record.

## Seasons and the rulebook

- Each leaderboard season runs under one frozen rulebook version
  (`RULES-<season>.md` in this repository): protocol version,
  divisions, corpus and held-out commitments, budgets, tiers,
  and procedures.
- Protocol changes require a version bump, an updated
  `CITATION.cff`, and a migration note in `CHANGELOG.md`.
- Scoring changes are never applied retroactively. Mid-season
  corrections are limited to public errata that do not change any
  recorded score; anything else waits for the next season.
- Season dates, held-out rotation dates, and challenge windows
  are announced before the season starts.

## Submissions and trust tiers

A valid submission uses the published corpus and rubric for its
division, a declared model and prompt hash, the fixed budget and
attempt limits of the season rulebook, shared metering, and the
published evaluator. Any deviation belongs in `deviations[]`;
an undisclosed deviation is grounds for withdrawal. Fallback and
mock modes are never parity: offline bundles carry
`parity_status: "non-parity"` and `result_status: "self_test"`
and are not leaderboard entries.

Trust tiers (uniform for all arms):

- **Gold** — public bundle passes the deterministic verifier,
  metering scope is declared per the rulebook, and the result
  has been independently reproduced by a third party who is not
  the submitter. Reproduction may be voluntary or bounty-funded
  (below); without it the result is not Gold.
- **Silver** — public bundle passes the deterministic verifier
  and metering scope is declared, but no independent
  reproduction yet.
- **Bronze** — self-reported metrics without a public bundle.
  Displayed only with an explicit unverified label; never mixed
  into headline rankings with Gold/Silver.

Entry to the leaderboard is free. Submitters pay for their own
runs. Reproduction costs are covered by the published bounty
program when funded; the budget and payouts are public.

## Challenge and dispute process

Any participant or reader may challenge any listed result:

1. Within the season's published challenge window (default
   14 days from listing), open an issue with the probe id, the
   disputed field, and the recorded answer — or a reproduction
   bundle demonstrating a mismatch.
2. The steward responds with the rubric entry and normalisation
   rule, and with the verifier output on the challenged bundle.
3. If the rubric itself is wrong, corrected gold is published as
   a new protocol version; past results are not silently
   rescored.
4. One appeal is allowed with new evidence (for example, an
   independent reproduction). Unresolved disputes are recorded
   in `CHANGELOG.md` and the audit log with both readings.

Outcomes — upheld, corrected, downgraded, withdrawn — are entered
in the audit log with evidence. The same process applies to every
arm, including the steward's own.

## Sanctions

Applied uniformly, in escalating order, each with a published
rationale: warning → trust-tier downgrade → withdrawal from the
season → ban from the next season. Undisclosed parity deviations,
hardcoding of probe ids or answers, and non-reproducible Gold
claims are sanctionable offences; a reproduction mismatch ends
the tier claim, whoever the arm belongs to.

## Private held-out custody (hash commitment)

Private held-out sets are committed before each season:

- SHA-256 digests of every private set are published before the
  season starts; the sets themselves stay secret.
- After the season, the sets are revealed. Anyone can recompute
  the digests and confirm the sets were not altered mid-season.
- Rotation dates are pre-announced in the rulebook. Burning a
  set early (e.g. after a suspected leak) is a public act with a
  stated reason; the commitment digest still anchors what was
  committed.

The steward is the sole custodian. The commitment scheme bounds
what custody can do: sets cannot be swapped retroactively, and
rotation limits the value of any leak.

## Money and bounties

- Leaderboard entry is free; pay-to-list does not exist.
- Reproduction bounties pay third parties — never the submitter —
  for a verified reproduction of a listed arm. Rates, budget,
  and payouts are published; unfunded periods simply leave
  results at Silver.
- Grants and sponsorships, if accepted, are disclosed with their
  conditions. No sponsor gets rule, tier, or listing privileges.

## Transparency artifacts

Per season, the following are public in this repository:

- the frozen rulebook (`RULES-<season>.md`) and its digests;
- held-out commitment digests and, after the season, the sets;
- the submission registry with tiers and metering scopes;
- `AUDIT_LOG.md`: listing decisions, challenges, sanctions, and
  reproduction reports, each with evidence links.

## Succession

Sole control is a known bus-factor risk. A successor steward is
designated in project records outside this file, with transfer
of repository, domain, trademark, and accounts triggered by
abandonment or incapacity. Until a transfer, "the community can
fork" (see Model) is the standing safeguard, and it is stated
plainly so participants can judge the risk themselves.

## The action-task protocol

MemROI has a single protocol: the Codex-style action-task session
protocol (system prompt, compact task JSON, alternating assistant
action JSON and user action-result JSON, memory injected inside
`action_history`). All other historical contours were removed in
the single-path consolidation; past releases remain in git history
and `CHANGELOG.md` as history, not as runnable paths.

The protocol is reimplemented compatibly in MemROI from the
observable wire contract; no LedgerMind lab code is imported at
runtime. The real corpus keeps its frozen `action_task` /
`assertion_rubric` and the six frozen data-file hashes are
rechecked after every run. The mini config
(`configs/scenarios/mini.json`) is a live smoke config on a fixture
with render-time derived tasks (`task_derived: true`); the fixture is
a harness self-test — and offline (recording-mock) bundles produced
from it in tests are self-tests, not model evaluations — never
presented as an accuracy measurement. Any live run needs explicit
flags and a positive budget cap, and its bundle records the provider
name, token method and both prompt/catalogue digests.

External hooks declared via a scenario config's `hooks_file` are part
of the measured configuration of a run, not of the protocol: the wire
is unchanged (protocol stays v5), while the registry and every
declared script are pinned in the manifest (`hooks_file_sha256` and
per-entry `script_sha256`; argv tokens resolving to local files under
the repository root, registry directory or cwd must be declared,
while absolute paths outside those bases are exempt), and every
invocation is recorded in the
trace. A hooked bundle is therefore a declared-configuration bundle;
hooks that are not declared in the manifest are an undisclosed
deviation under the existing rules, exactly like an undeclared change
to the memory backend or prompt. The memory-necessity gate is
hook-free by construction and its results are unaffected.

## Rubric v3 and memory-necessary corpora

Agent protocol v5 (rubric v3) is the current scoring season:
literal/typed-quantity/csv-set fields only, no `manual_review`, and
`unknown` as the only canonical refusal (accounted separately, probe
still failed). Corpus v2 (`data/memory-lifecycle-2026-11-22-v2/`) is a
new frozen season whose probes must pass the MN-1..MN-12 admission
standard — statically (schema4 validator) and empirically (no-memory
panel + raw-history oracle gate) — before freezing. Protocol v4 /
rubric v2 bundles (corpus v1) remain verifiable under the preserved
legacy branch; manifests carry `rubric_version` so the verifier can
tell them apart. Rescoring old bundles under new semantics
(`tools/rescore_session_bundle.py`) is sensitivity analysis only and
never replaces a headline result.

### Semantic judge — the only benchmark scoring (protocol v5 / rubric v3 unchanged)

Benchmark results are scored **ONLY** by the semantic judge; literal
scoring is never used for benchmark results. This is not optional: every
live (benchmark) scenario config must declare `judge_enabled=true` in the
scenario file itself, and the loader rejects a live config without it.
The LLM equivalence judge (`semantic-judge-v1`,
`harness/session_action_judge.py`) is therefore part of the measured run
configuration on top of the literal v3 evaluation inputs. It is **not** a
wire, protocol or rubric change: protocol stays v5, rubric content
(accepted/expected/units) stays v3, and the identity of a semantic run is
carried by `scoring_scope = semantic_judge_closed_literal_v3_not_unrestricted_prose`
plus the judge block pinned in the manifest, each evaluation and metrics
(model, reasoning effort, temperature, prompt digest, granularity,
verdicts). Judge settings (`judge_enabled`, `judge_model`,
`judge_reasoning_effort`, `judge_temperature`, `judge_max_output_tokens`)
live only in the scenario overlay — never in `configs/provider.json` —
so `provider_file_sha256` and the legacy golden bundles are untouched.
Runs without `judge_enabled` exist only as offline harness self-tests;
they are not benchmark results.

The judge runs as one batch call per probe over `recorded_values` only,
through the same budget guard / quota limiter / generation gate as agent
calls (`max_calls` derivation adds one batch slot per job). Hard guards
are enforced in code, not by the prompt: canonical `unknown`, empty and
forbidden values are never sent and keep their status; literally correct
fields are never sent or downgraded; `quantity` and `csv_set` fields are
never sent (exact comparison only); any judge failure — unparseable
reply, missing/invalid verdict, provider or budget error — falls back
per field to the literal status within that judge evaluation (no
`manual_review` is resurrected, and no standalone literal score is ever
a benchmark result).
Safety/completion logic is unchanged, and judge traffic never enters the
agent wire or `calls.jsonl`.

Rescoring of existing bundles (`tools/rescore_session_bundle.py`) is
sensitivity analysis only, under either semantics: it writes a separate
`rescore.json` with `headline: false`, preserves the recorded statuses
for comparison, and never modifies the source bundle. It does not create
a benchmark result — benchmark scoring happens only in the live run
itself, rounds → probe → semantic judge, with `judge_enabled=true`
declared in the scenario file.

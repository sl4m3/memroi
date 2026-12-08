# Governance — MemROI v0.2

## Neutrality

MemROI measures a question, not a vendor. The eight v0.2 arms —
`raw_history`, `mem0`, `reme`, `cognee`, `hindsight`, `supermemory_local`,
`claude_mem` and `ledgermind` — use the same corpus, rubric, evaluator,
attempt limit and metering boundary. No arm has a privileged path, budget,
data or retrieval setting. The harness works without any commercial product.

## Separate action-task contour

The action-task session baselines are an additive contour, not a replacement
for the event-contour results above. They reimplement a public protocol
compatibly in MemROI; no LedgerMind lab code is imported at runtime. The real
corpus keeps its frozen `action_task` / `assertion_rubric` and the six frozen
data-file hashes are rechecked after every run. The mini config is an offline
self-test with render-time derived tasks (`task_derived: true`) and a recording
provider; it is never presented as an accuracy measurement. Any live run needs
explicit flags and a positive budget cap, and its bundle records the provider
name, token method and both prompt/catalogue digests.

## Conflict of interest

Stanislav, the project owner, also maintains LedgerMind. Its `local/` is
BUSL-1.1, its Rust Core is closed, and any live run is owner-only. An archived
pilot arm used it. This is disclosed here, in `README.md` (`Author &
Disclosure`), in `THIRD_PARTY_NOTICES.md`, and at the top of the pilot
appendix. The pilot is an internal author's run, explicitly not a leaderboard.
No v0.2 preview bundle is a competitive result, and no live LedgerMind result
is published. Reviewers should treat any neutrality claim as a claim about the
protocol, not about the author's affiliations.

## Parity rule

A submitted result is valid only if it uses the published corpus, public
rubric, declared model and prompt hash, fixed budget, `top_k=8`, single
attempt, shared metering and the published evaluator. Any deviation belongs
in `deviations[]`; undisclosed deviation is grounds for withdrawal. Fallback
and mock modes are never parity: preview bundles carry
`parity_status: "non-parity"` and `result_status: "self_test"`.

There is no v0.2 leaderboard. Live smoke and real bundles are deferred to
v0.2.x, after pinned images, keys and an approved budget exist, and only after
independent runs. A public comparison would require external reproduction and
variance, which are goals for v1.0.

## Dispute process

1. Open an issue with the probe id, the disputed field and the recorded
   answer.
2. The maintainer responds with the rubric entry and normalisation rule.
3. If the rubric itself is wrong, corrected gold is published as a new
   protocol version; past results are not silently rescored.
4. Unresolved disputes are recorded in `CHANGELOG.md` with both readings.

## Advisory board

v1.0 will establish an advisory board with at least one member unaffiliated
with the author and with any measured system. Until then, governance is the
owner's responsibility and this disclosure is the safeguard.

## Changes to the protocol

Protocol changes require a version bump, an updated `CITATION.cff`, and a
migration note in `CHANGELOG.md`. Scoring changes are never applied retroactively.

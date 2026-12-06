# Governance — MemROI v0.1

## Neutrality

MemROI measures a question, not a vendor. LedgerMind is one potential adapter
among equals: no privileged path, budget, data, metric or retrieval setting.
The harness works without it; the public corpus and synthetic example can be
used without acquiring any commercial product.

## Conflict of interest

Stanislav, the project owner, maintains LedgerMind. An archived pilot arm used
it. This is disclosed here, in `README.md` (`Author & Disclosure`), and at the
top of the pilot appendix. The pilot is labelled an internal author's run and
is explicitly not a leaderboard. Reviewers should treat any claim of
neutrality as a claim about the protocol, not about the author's affiliations.

## Parity rule

A submitted result is valid only if it uses the published corpus, public
rubric, declared model and prompt hash, fixed budget, `top_k=8`, single
attempt, shared metering and the published evaluator. Any deviation belongs
in `deviations[]`; undisclosed deviation is grounds for withdrawal.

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

# Contributing to MemROI

MemROI measures memory systems for coding agents. The people best placed
to check it are the developers of those systems, and their reports are
the main way the benchmark gets better. This file says how to report a
problem, how to send a fix for your own arm, and what happens to the
leaderboard afterwards.

Disclosure: the maintainer also develops LedgerMind, one of the arms
(`GOVERNANCE.md`, "Conflict of interest"). Everything below applies to
LedgerMind exactly as to every other arm.

## Reporting a problem

Open an issue with one of the forms (Issues → New issue):

| Form | Use it when |
| --- | --- |
| Arm setup bug | A memory system is not run the way its developer ships it: wrong default, missing shipped feature, wrong version, wrong wiring. |
| Harness bug | MemROI's own code is wrong: runner, simulator, judge, budget guard, metering, pricing, verifier, cycle driver. |
| Scoring or rubric dispute | A field was scored wrong, or the gold answer is wrong. |
| Bias report | The benchmark favours or handicaps an arm, including LedgerMind. |

A report is easiest to act on when it names the arm, the bundle (its path
in the runs dataset and the dataset tag), the probe id and field where it
applies, and expected vs got. Security problems (a leaked key, private
data in a bundle) go privately, as `SECURITY.md` says.

## How arms are configured

- **As shipped.** Each arm runs its product the way the developer ships
  it: shipped defaults, shipped features (a reranker, a background
  "dream", plugin instructions), shipped limits. MemROI does not add
  features a product lacks and does not remove features it has. There is
  no benchmark cap on what a memory injects; only the `sqlite_fts5`
  baseline, which has no developer of its own, keeps a 4096-token
  injection budget.
- **Shared models.** Every arm uses the same generation model, and
  products that use a reranker or embeddings get the shared local
  services, so no arm wins by a bigger model. Exceptions are declared
  per arm.
- **Local only.** Every arm runs locally or self-hosted. Cloud versions
  of a product are not measured.
- **Product bugs are not patched.** If the product itself has a bug, it
  stays in the measurement and belongs upstream. Once a release fixes
  it, send a PR that bumps the pin.
- **Harness bugs are fixed.** If MemROI itself breaks a shipped default
  (for example a run is shorter than a real session and a timer never
  fires), that is our bug and we compensate for it.
- **Every deviation is declared.** Anything that differs from the
  shipped product is listed in the arm's `deviations[]` in the run
  manifest and in the arm's backend module.

## Sending a fix for an arm

1. Fork the repository and branch from `main`.
2. Change only your arm: `configs/<arm>.json` and/or
   `harness/<arm>_backend.py` (plus its `*_server.py` helper if it has
   one). A version bump changes the pin and, where the config has one,
   the digest.
3. In the PR description, cite the upstream evidence for the shipped
   behaviour: a file and line at a tag or commit, or the official docs.
   "It scores better" is not evidence; "this is the default in release
   X" is.
4. Add or adjust a deterministic offline test (no network) for the new
   behaviour.
5. Run the checks below and sign off the commit (DCO).

A fix is reviewed against the rules above, not against its effect on
the score.

## What happens to the leaderboard

- A merged fix changes `main`, not published results. Published bundles
  and their dataset tag stay as they are; nothing is rescored
  retroactively (`GOVERNANCE.md`, "Seasons and the rulebook").
- The affected arm is rerun with the same number of runs as the other
  arms, its new bundles and digests are published under a new dataset
  tag, and the next leaderboard release lists the new row with the tag
  it came from. The old row stays in history.
- A fix to the rubric or the gold answers is a new protocol version,
  and every arm is rerun under it.
- A harness fix that affects several arms is handled the same way: every
  affected arm is rerun for the next release.

## Reproducing a result

Anyone can reproduce a listed arm (see "Verification and reproduction"
in `README.md`). An independent reproduction by someone other than the
submitter is what moves an arm from Silver to Gold (`GOVERNANCE.md`,
"Submissions and trust tiers"). Share your bundles as a pull request to
the runs dataset on Hugging Face (`hf upload ... --create-pr`) or as a
dataset of your own, and open an issue that links them.

## Rules for code changes

- Scoring stays deterministic first: typed assertion rules over recorded
  action fields. The semantic judge only reviews literally incorrect
  `closed_literal` fields and can only upgrade them; its verdicts are
  stored in the bundle and re-applied by the audit.
- Gold (`expected`/`forbidden`) is used only by the scorer. The provider
  and the memory systems never see rubric gold, probe answers, or future
  evidence; probe steps are read-only and their answers are never
  ingested.
- No privileged paths: every arm uses the same agent model, prompt,
  budget guard, metering boundary, and attempt policy.
- Offline by default: live calls require `mode: live`, `allow_live`, a
  model, a positive budget cap, and `max_calls`. Tests never call a
  network.
- No credentials, local paths, or secrets in code, configs, or bundle
  output. API keys come from the environment variable named by
  `api_key_env` or from the file named by `provider_token_file`.
- Keep product-specific code out of the harness core: it belongs in the
  arm's own backend module.

## Checklist for a pull request

- [ ] Same corpus/rubric digests as the published files
      (pinned in `tests/test_session_action_runner.py`).
- [ ] New behaviour has a deterministic offline test:
      `pytest tests/ -q` green.
- [ ] `python -m compileall -q harness tools examples/mini-15-rounds`.
- [ ] Bundles still verify (`tools/audit_bundle.py`).
- [ ] Deviations from the shipped product are declared.
- [ ] `CHANGELOG.md` entry under "Unreleased".

## Developer Certificate of Origin

All commits must be signed off:

```
git commit -s -m "description"
```

This adds `Signed-off-by: Name <email>` and certifies DCO 1.1: you
authored the contribution or otherwise have the right to submit it under
Apache-2.0. There is no CLA. Inbound and outbound licenses are both
Apache-2.0 for code.

Documentation changes must keep the neutral tone and the disclosed
conflict of interest in `GOVERNANCE.md`.

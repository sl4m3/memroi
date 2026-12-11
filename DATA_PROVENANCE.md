# Data provenance — MemROI v0.1

## Origin

The published corpus is a **derivative** of a real continuous-history corpus
assembled in November 2026 from the author's own work sessions. It is a
development set, not a held-out test set.

| Property | Value |
|---|---|
| Original file digest (SHA-256, not published) | `1fd4d52163294f166fd481569bb6ab3f5654852ad0e3bdace72f74ce6158934f` |
| Published derivative file digest | `92252708ab0ae7b11d6878d5a5f64589a920370e6d58997c80ea6f26e2b01e68` |
| Scenarios | 12 |
| Probes | 24 |
| Checked fields | 110 |
| Sessions | 5 |
| Source messages | 1240 |
| Replay rounds | 323 source rounds (3351 event rows in schema v4) |

323 is the source-suite round count retained for continuity with the pilot: a
round is a user-started segment plus any stage prelude; the published file
exposes 3351 event rows and 1240 source messages. The harness does not
recompute the round count.

The original and derivative differ only by the home-directory username
replacement and the hashes derived from it; see `REDACTION.md`.

## Original vs derivative

The archived pilot's `artifact-digests.json` and `summary.json` pin the
**original corpus** (`1fd4d521…`). The corpus in
`data/memory-lifecycle-2026-11-22/corpus.json` is the **derivative**
(`92252708…`). Byte-level comparison between the two sets will therefore
fail by design; this is recorded rather than hidden. The pilot is evidence
that the protocol was run once, not a leaderboard on the published corpus.

## Consent and preserved cases

| Case | Treatment | Basis |
|---|---|---|
| Court-template example I1/R2 (`Zotov V.N.`, `...`) | Unchanged | Template output, not a real case; no person or case placeholders introduced |
| Spanish client-site example I2/I3/K1/K3/E3 (`Soluciones`) | Unchanged | Author's own project; consent confirmed |
| Author email and IP fragments | Unchanged | Consent confirmed |
| Placeholders `[SECRET]`, `***`, `[REDACTED]`, `[LONG_IDENTIFIER]` | Unchanged | Not live values |
| Absolute home-directory username | Replaced with `<user>` | Author's own local path |
| Live secret values | None found in v0.1; replace with `<secret>` after rotation if ever found | Release security scan |

No third-party identities were scrubbed. Context, errors and tool-call
fragments were preserved because they define the task.

## Limitations

- No independent privacy review or external reproduction is published.
- Consent statements above are the author's; upstream third parties were not
  contacted for this release.
- The corpus is real work data with realistic imperfections; it is not a
  sanitised showcase.

## Files and how they are checked

Each data directory has three files that must agree:

- `corpus.json` is the source of truth: scenarios, stages, probes and
  the action tasks. Its `sha256` field is the canonical digest of the
  file's content without that field (JSON with sorted keys, compact
  separators, UTF-8).
- `sessions.json` is the Chat-history view of the corpus that agents
  replay. `source.corpus_sha256` records which corpus content it was
  built from. Each probe has one checkpoint; its `message_count` is the
  number of Chat messages (`messages[:message_count]`) the agent sees
  before the probe. Chat messages are not source events: a source event
  that holds several tool calls becomes several messages, and a tool
  result without its call gets a synthetic assistant message (marked in
  `meta`), so message counts differ from event counts by design.
- `rubric.json` holds the gold answers (`expected`) and accepted values
  per field. Agents never see it.

`python tools/check_data.py` checks both shipped directories: the two
digests, declared probe and field counts, the same probes in all three
files, resolvable `rubric_ref`s, one in-range checkpoint per probe, an
expected value for every scored field, and that every tool message
answers an earlier tool call. The test suite runs the same check. After
an intentional edit of `corpus.json`, run
`python tools/check_data.py --fix-digest` to refresh the two digest
strings (nothing else is rewritten), then update the pinned file digests
in this document and in `tests/test_session_action_runner.py`.

The converter that produced the current `sessions.json` from
`corpus.json` is not in this repository. The earlier converter
(`tools/convert_corpus_to_sessions.py`, removed in `ec55e24`) predates
the current corpus and rejects it, so `sessions.json` cannot yet be
rebuilt from the repository alone; the consistency check above is what
ties the two files together until that converter is published.

## Redistribution

Real corpus: CC BY 4.0 with attribution. Rubric and docs: CC BY 4.0.
Synthetic quick-start corpus: CC0 1.0. Code: Apache-2.0. See `LICENSING.md`.

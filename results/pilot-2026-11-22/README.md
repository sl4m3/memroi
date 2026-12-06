# Internal pilot, author's run, not a leaderboard

> **Internal pilot, author's run, not a leaderboard.** These numbers come
> from one author-operated validation run on the **original, non-published
> corpus**. They are not a comparison on the published corpus and must not be
> presented as a current ranking.

**Conflict of interest.** The author maintains LedgerMind, which is one of
the eight archived arms. No arm receives privileged budget, data or metrics
in the protocol; the author's relationship is disclosed openly in
`../../GOVERNANCE.md`.

## What this archive is

The archive records a completed manual semantic review of one run per arm:
12 scenarios, 24 probes, 73 checked fields, eight arms. It demonstrates that
the protocol, rubric and metering can be executed and audited. It does **not**
demonstrate reproducibility: there is no variance, no second reviewer and no
external reproduction.

| File | Contents |
|---|---|
| `summary.json` | Aggregates for all eight arms. Digests refer to the original corpus. |
| `rubric.json` | 24 probes / 73 fields, identical to the public rubric. |
| `evidence.json` | 8 × 24 recorded answers with manual semantic verdicts. |
| `artifact-digests.json` | Digests of the original run artifacts (not re-checkable without them). |
| `hashes.sha256` | Original corpus and configuration digests recorded before the run. |
| `accuracy-vs-cost.svg` | Static chart, archived for reference only. |
| `manifests/*.json` | Per-arm versions, budgets, retrieval settings and data-handling flags. |
| `verify.py` | Offline consistency checker, standard library only. |

## Provenance caveat

`hashes.sha256`, `summary.json` and `artifact-digests.json` describe the
**original** corpus (`1fd4d521…`). The public corpus in
`../../data/memory-lifecycle-2026-11-22/corpus.json` is a **derivative**
(`b4cc2437…`) after the minimal username replacement. Hashes therefore do not
match by design; `../../DATA_PROVENANCE.md` explains the difference.

Two accounting keys in `summary.json` were renamed for the public copy
(`author_system_and_raw_history`, `author_system_memory`); values are
unchanged.

## How to verify

From the repository root:

```bash
python results/pilot-2026-11-22/verify.py
```

It prints `PASS` or `FAIL` and exits `0` or `1`. It checks JSON validity,
arm and probe counts, rubric totals, verdict/summary agreement, digest shape,
chart labels and the absence of unpublished fields. It cannot re-hash the
private source artifacts.

## Caveats

- One run per arm; no repeated-run variance.
- Manual verdicts were produced by a single reviewer and confirmed by the
  project owner, not by independent adjudication.
- The chart is archived context, not the README headline.

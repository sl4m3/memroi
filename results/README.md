# Results policy

MemROI v0.1 and v0.2 publish **no winner table**. There is no public leaderboard yet.

`pilot-2026-11-22/` is an **archived internal appendix**: one author-run
validation of the protocol on the original (non-published) corpus. It is kept
as evidence that the scoring and accounting pipeline was exercised end to end.
It is not a comparison of systems on the published derivative, and its numbers
must not be quoted as current results.

- Banner: Internal pilot, author's run, not a leaderboard.
- Conflict of interest: the author maintains LedgerMind, one of the archived
  arms; full disclosure in `../GOVERNANCE.md`.
- Provenance: the archived digests refer to the original corpus, not to the
  published derivative. See `../DATA_PROVENANCE.md`.

## v0.2 preview bundles

`preview-v0.2/<adapter>/` holds eight **adapter preview** bundles: offline
fallback self-tests with the mock provider, not live results, not submissions
and not a leaderboard. Every bundle is labelled `parity_status: "non-parity"`
and `result_status: "self_test"`, and no probe answers are published. The
24/24 outcome proves the protocol path works; it is not an accuracy claim.

Regenerate and verify them deterministically from the repository root:

```bash
python tools/make_preview_bundles.py
python tools/make_preview_bundles.py --check
```

Future live bundles must follow `../SUBMISSIONS.md`: same corpus, declared
parity settings, metering at the provider boundary, and a machine-readable
manifest. A public comparison requires independent runs and is deferred beyond
this preview.

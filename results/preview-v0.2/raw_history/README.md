# Adapter preview: raw_history

**Adapter preview, offline self-test, not a live result, not a leaderboard.**

- Adapter version: `0.1.0`; service version: `None`.
- License: Apache-2.0 (harness code).
- Mode: `live`; parity: `non-parity`; result status: `self_test`.
- Cost: `agent_only`; memory `not_applicable`; USD computed by the harness from metered usage.
- Conflict of interest: None declared.

Declared deviations:

- `offline_mock_provider`

Reproduce from the repository root (Python 3.10+, standard library only):

```bash
python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter raw_history --output /tmp/memroi-raw_history-preview.json
python tools/make_preview_bundles.py --check
```

The 24/24 outcome is an offline harness self-test with a mock answer fixture. It is **not** adapter accuracy, a live service result, a submission or a leaderboard entry. Probe answers are not published. No service image, key, Docker daemon or network was used.

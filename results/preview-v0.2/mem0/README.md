# Adapter preview: mem0

**Adapter preview, offline self-test, not a live result, not a leaderboard.**

- Adapter version: `0.1.0`; service version: `2.2.1`.
- License: Apache-2.0 (Mem0 OSS service).
- Mode: `fallback`; parity: `non-parity`; result status: `self_test`.
- Cost: `agent_only`; memory `unmetered`; USD computed by the harness from metered usage.
- Conflict of interest: None declared.

Declared deviations:

- `offline_mock_provider`

Reproduce from the repository root (Python 3.10+, standard library only):

```bash
MEMROI_MEM0_MOCK=1 python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter mem0 --output /tmp/memroi-mem0-preview.json
python tools/make_preview_bundles.py --check
```

The 24/24 outcome is an offline harness self-test with a mock answer fixture. It is **not** adapter accuracy, a live service result, a submission or a leaderboard entry. Probe answers are not published. No service image, key, Docker daemon or network was used.

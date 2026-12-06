# Adapter preview: supermemory_local

**Adapter preview, offline self-test, not a live result, not a leaderboard.**

- Adapter version: `0.0.9`; service version: `0.0.9`.
- License: Public repository MIT; server binary proprietary/lite, SPDX unverified, 10k-document limit.
- Mode: `fallback`; parity: `non-parity`; result status: `self_test`.
- Cost: `agent_only`; memory `unmetered`; USD computed by the harness from metered usage.
- Conflict of interest: None declared.

Declared deviations:

- `top_k_10_to_8`
- `limit_10_to_8`
- `threshold_0_0_vs_default`
- `embedding_768_local_vs_pilot_2000_unverified`
- `api_v5_vs_pilot_v4`
- `fallback_retrieval`
- `offline_mock_provider`

Reproduce from the repository root (Python 3.10+, standard library only):

```bash
MEMROI_SUPERMEMORY_MOCK=1 python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter supermemory_local --output /tmp/memroi-supermemory_local-preview.json
python tools/make_preview_bundles.py --check
```

The 24/24 outcome is an offline harness self-test with a mock answer fixture. It is **not** adapter accuracy, a live service result, a submission or a leaderboard entry. Probe answers are not published. No service image, key, Docker daemon or network was used.

# Adapter preview: claude_mem

**Adapter preview, offline self-test, not a live result, not a leaderboard.**

- Adapter version: `16.0.4`; service version: `16.0.4`.
- License: Apache-2.0.
- Mode: `fallback`; parity: `non-parity`; result status: `self_test`.
- Cost: `agent_only`; memory `unmetered`; USD computed by the harness from metered usage.
- Conflict of interest: No public COI statement found; unverified.

Declared deviations:

- `limit_instead_of_top_k`
- `mixed_search_results`
- `embedding_384d_vs_benchmark_2048`
- `version_drift_16_0_4_vs_17_2_4`
- `format_json_unverified`
- `payload_contract_unverified`
- `fallback_retrieval`
- `offline_mock_provider`

Reproduce from the repository root (Python 3.10+, standard library only):

```bash
MEMROI_CLAUDE_MEM_MOCK=1 python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter claude_mem --output /tmp/memroi-claude_mem-preview.json
python tools/make_preview_bundles.py --check
```

The 24/24 outcome is an offline harness self-test with a mock answer fixture. It is **not** adapter accuracy, a live service result, a submission or a leaderboard entry. Probe answers are not published. No service image, key, Docker daemon or network was used.

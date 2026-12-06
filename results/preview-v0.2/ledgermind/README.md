# Adapter preview: ledgermind

**Adapter preview, offline self-test, not a live result, not a leaderboard.**

- Adapter version: `5.0.0`; service version: `5.0.0`.
- License: BUSL-1.1 (local/); Apache-2.0 (protocol/integrations/cloud); closed Core.
- Mode: `fallback`; parity: `non-parity`; result status: `self_test`.
- Cost: `agent_only`; memory `unmetered`; USD computed by the harness from metered usage.
- Conflict of interest: The project owner also maintains LedgerMind; the adapter is one arm among equals and no live run is included.

Declared deviations:

- `limit_instead_of_top_k`
- `raw_round_schema_unverified`
- `closed_core_required_for_live`
- `pilot_config_unavailable`
- `fallback_retrieval`
- `offline_mock_provider`

Reproduce from the repository root (Python 3.10+, standard library only):

```bash
MEMROI_LEDGERMIND_MOCK=1 python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter ledgermind --output /tmp/memroi-ledgermind-preview.json
python tools/make_preview_bundles.py --check
```

The 24/24 outcome is an offline harness self-test with a mock answer fixture. It is **not** adapter accuracy, a live service result, a submission or a leaderboard entry. Probe answers are not published. No service image, key, Docker daemon or network was used.

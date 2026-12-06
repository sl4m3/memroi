# Result bundle specification — protocol v0.2

A **submission** is a real, reproducible run of a memory arm on the published
corpus with an explicit result status. An offline fallback/self-test bundle is
**not** a submission and **not** a leaderboard entry, even when it uses the
same directory layout.

```
submission.json     # machine-readable manifest
results.json        # one record per probe, without published answers
cost-ledger.jsonl   # agent and memory usage/cost, including failed billed calls
hashes.sha256       # corpus, rubric, results and submission digests
README.md           # method, reproduction, versions, deviations, limitations
```

## v0.2 manifest fields

- `schema_version: 2`, `protocol: "memroi-0.2"`;
- `adapter`, `adapter_version`, `service_version` (`null` for `raw_history`,
  `2.2.1` for Mem0 OSS), `adapter_mode` (`live` / `fallback` / `mock`);
- `parity_status` (`parity` / `non-parity`), `result_status`
  (`self_test` / `live`), `self_test`;
- `corpus_sha256`, `rubric_sha256` — must match the published files;
- `deviations[]` — every departure from parity; fallback/mock is always
  `non-parity`, never a live claim;
- `limits{}` — declared service and adapter limits;
- `cost_scope`, `memory_cost_status`, `memory_usage`, `memory_cost_usd`;
- `provider`, `prompt_hash`, `prompt_hash_kind` (`"none"` for the offline
  fixture, `"template"` for a prompt-template hash; rendered per-probe
  hashing is deferred);
- `top_k=8`, `max_attempts=1`, `metering_point: "provider_boundary"`;
- `license`, `coi`, and `notes` explaining the result status.

## Result fields

Per probe: `probe_id`, `verdict`, `context_items`, token `usage` including
`failed_billed_calls`. Answers are never published for self-test bundles: the
offline fixture reads the public answer key, so publishing its answers would
be a leak of gold, not a result. Live bundles may publish answers under the
same protocol with `result_status: "live"`.

## Rules

- No answer or gold may be ingested into memory.
- The public evaluator decides success; a bundle may not rescore itself.
- Failed billed calls count toward cost. USD is computed by the harness from
  explicit usage, never self-reported by an adapter or inferred from text.
- Missing or undisclosed deviations make a bundle `non-parity`; a fallback
  presented as `live` is grounds for withdrawal.
- `results/pilot-2026-11-22/` is an archived appendix on the original corpus,
  with its own digests and COI banner. It is not a v0.2 submission.
- v0.1 runner reports keep `schema_version: 1` and `protocol: "memroi-0.1"`
  and remain readable; only bundle manifests use v0.2 labels.
- Bundles and documentation are published under CC BY 4.0 with attribution.

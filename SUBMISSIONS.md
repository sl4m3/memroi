# Result bundle specification — protocol v0.1

A submission is a directory with:

```
submission.json     # manifest: adapter, versions, model, prompt hash, parity, deviations
results.json        # one record per probe: probe_id, answer, verdict, usage, cost
hashes.sha256       # corpus, rubric and bundle digests
README.md           # method notes, limitations, author and affiliation
```

## Manifest fields (required)

- `schema_version`, `protocol: "memroi-0.1"`;
- `corpus_sha256`, `rubric_sha256` — must match the published files;
- `adapter`, `adapter_version`, `agent_model`, `embedding_model`, `top_k=8`;
- `prompt_hash`, `prompt_hash_kind` (`"template"` in v0.1, `"none"` for the
  offline fixture), `budget_usd`, `timeout_s`, `retry_policy`, `max_attempts=1`.
  v0.1 hashes the system-prompt template; per-probe rendered-prompt hashing is
  a v0.2 item;
- `metering_point: "provider_boundary"`, `pricing_source`, `price_date`;
- `deviations[]` — every difference from parity, with a reason;
- `author`, `affiliation`, `conflicts_of_interest`.

## Result fields (required per probe)

`probe_id`, `answer` (closed field mapping), `status`, `success`,
`incorrect_fields`, `forbidden_current_fields`, token usage split into
`input/cached/uncached/output/reasoning`, `successful_calls`,
`failed_billed_calls`, `cost_usd`.

## Rules

- No answer or gold may be ingested into memory.
- The public evaluator decides success; submissions may not rescore themselves.
- Failed billed calls count toward cost.
- A submission without a complete `deviations[]` is not comparable and will
  be marked non-parity rather than rejected silently.
- Submissions are published under CC BY 4.0 with attribution.

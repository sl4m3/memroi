# Plain Chat Completions session baselines

Plain Chat Completions is the canonical basic protocol for MemROI session
baselines. The action-task LedgerMind-platform contour stays as an explicitly
labelled parity mode. Neither contour imports platform source; both work
offline by default.

## Wire

Three arms, one provider call per probe (`step=1`):

| arm | messages after `system` | injection count |
|---|---|---|
| `no_memory` | one `user` | 0 |
| `raw_history` | verbatim schema v3 `probe_messages()` prefix, then one `user` | `len(prefix)` |
| `sqlite_fts5` | one `developer`, then one `user` | `min(top_k, returned_rows)` |

`system` is `PLAIN_SYSTEM_PROMPT` with the same `Answer in <language>.` prefix
as action-task. It carries no gold. `probe.user_message` is never part of the
prefix. `meta` and `source_key` are dropped at message level; the frozen
corpus may still contain source ids inside tool-call argument strings, which
are copied verbatim in `raw_history`.

`raw_history` measures `benchmark_tokens(canonical_json(prefix_messages))`
against `context_budget_tokens` (1,000,000 by default — a model context
window, not a retrieval budget). Oversize is a visible `context_overflow`
with zero provider calls; no truncation or silent fallback.

`sqlite_fts5` reuses `FTS5_TEMPLATE`/`FTS5_DEVIATION`: one message per FTS5
row, `role`/`seq` UNINDEXED, BM25 ASC / rowid DESC, `top_k=8`, 4096-token
whole-record packing and a visible `omitted_count`. The query is the original
`probe.user_message`; the ranked snippets are numbered `M1: …`. If a provider
rejects the `developer` role with HTTP 400, one retry merges the same text
into `system` and marks `injection_role_fallback: "developer->system"` in the
call record, manifest and metrics. No injection is silently dropped.

## Prompt reduction (`reduced_v1`)

Real-corpus probes contain action-task scaffolding. Plain rendering applies a
deterministic reducer to the **public** prompt at render time; frozen data is
never rewritten:

- removes the sentence containing `through its action` and `then finish`;
- removes the whole `Initial observation: …` line;
- removes the whole `Available actions:\n{…}` block;
- preserves the Goal question, `Answer with the date only` / `Digits only`
  and the `Response fields (one literal value per field): …` block.

Mini prompts contain none of these markers, so the reducer is a no-op there.
Action-task parity **never** reduces its prompt. Manifest records
`prompt_policy: "reduced_v1"`, `prompt_reducer_version` and per-probe removed
kinds; each call record in `calls.jsonl` carries the removed fragments and
their digests plus original/reduced prompt digests.

## Extraction and scoring

`harness/session_plain_scoring.py` is deterministic, with no LLM judge and no
substring-fuzzy pass. First matching rule wins:

1. a valid JSON object whose keys (after casefold and `-`/space → `_`)
   cover all rubric fields;
2. keyed lines `[bullet] field :|= value` with all fields present;
3. one non-empty line after removing `Answer:`-style wrappers;
4. positional lines only when their count **equals** the field count.

Partial keyed sets, multi-line answers for one field and count mismatches are
`unparseable=true` → `manual_review`, never automatic `incorrect`. Missing
fields are never filled with `unknown`. Dates are canonicalised to
`YYYY-MM-DD` on both sides for ISO-like literals; natural-language dates stay
`manual_review`. Quantities strip digit-grouping separators and reuse
`classify_assertion()` from the action-task contour. Forbidden values are
checked through the same normalisation and always force `success=false`.
`manual_review` and `unparseable` are never success.

Provider answers with `content: null`, empty or non-string content become a
visible `unparseable` probe (or a `provider_error` after the one length retry)
rather than aborting the run.

## Provider hygiene

For `openrouter.ai` the reasoning parameter is nested
`{"reasoning": {"effort": ...}}`; other base URLs keep flat
`reasoning_effort`. One retry drops reasoning on HTTP 400, transient 429/5xx
retries are unchanged. `finish_reason=length` or empty content triggers one
retry of the same step with `max_tokens × 4` (4096 → 16384); both usages and
the summed cost are recorded. `usage.reasoning_tokens` is reported as
`metrics.tokens.reasoning.total / median_per_probe / max` with no hard gate.

Plain live provider sends neither `response_format` nor `tools`. Live access
requires `mode: live`, `allow_live`, a model, positive `budget_cap_usd`,
`max_calls`, `api_key_env` and an explicit `reasoning_effort`; the key is
resolved only through `ensure_api_key()` and never written to a bundle. The
live configs under `examples/session-baselines-plain/` are *not* executed in
offline verification.

## Bundles

`<out_dir>/<name>/<protocol>/<arm>/{manifest,metrics,probes.jsonl,calls.jsonl}`.
`protocol` is `plain` or `action_task`; putting it in the path prevents
collisions. `verify_plain_bundle()` checks protocol/prompt policy/session
schema version, one step per probe, final `user` with the reduced prompt
digest, 0/1 developer messages, injection counters, absence of gold keys at
object-key level and one call per completed probe. `provider_error` and
`context_overflow` probes are valid integrity results with an empty wire.
`verify_action_bundle()` likewise checks the `action_task` label.

## Reproduce offline

```bash
python tools/run_session_baselines_plain.py --config examples/session-baselines-plain/mini.json
python tools/run_session_baselines_plain.py --config examples/session-baselines-plain/real-offline.json
python tools/run_session_baselines.py --config examples/session-baselines/mini.json
python tools/run_session_baselines.py --config examples/session-baselines/real-offline.json
pytest -q
```

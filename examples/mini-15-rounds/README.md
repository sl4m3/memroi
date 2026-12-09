# Mini quick start — Lumen Freight (synthetic, CC0)

A fully fictional 18-round history for the Lumen Freight rollout. It contains
three fact changes — `deployment_window`, `owner` and `budget_usd` — and three
read-only probes P1–P3. `agent_view` contains only the goal, context and
response fields; gold is not exposed to the agent.

`corpus.json` and `rubric.json` are **CC0 1.0**. No real names, paths or
customer data appear here. The same action-task harness and evaluator are
used as for the real corpus; only the corpus flag `synthetic: true`
changes validation (no hardcoded 12/24 counts). Since the memory-necessary
migration the mini corpus is schema4 with rubric v3 (protocol v5):
`closed_literal`/`quantity` fields only, no `forbidden` keys, `unknown` is
the only canonical refusal, and each probe carries a `memory_necessity`
block. Live gate on mini: no-memory panel 0/3, raw oracle 3/3.

`sessions.json` is the OpenCode-shaped view of this fixture: one session
(`LF`), 18 messages and three probes kept outside the history. `checkpoints`
records the history prefix visible to each probe (P1 after the first stage,
P2/P3 after the second). It is a committed fixture; the runner loads it
directly. The synthetic source has tool rows but no tool
calls, so those five results point at explicitly marked placeholder calls
(`__placeholder__: true`, `unknown_tool`).

## Run

The mini fixture runs through the action-task session baselines
(offline recording mock, no keys, no network):

```bash
python tools/run_session_baselines.py \
  --config configs/scenarios/mini.json
```

Each of the three arms (`no_memory`, `raw_history`, `sqlite_fts5`)
writes a bundle (`manifest.json`, `metrics.json`, `probes.jsonl`,
`calls.jsonl`) under the config's `out_dir`. This is a harness
self-test (`task_derived: true`), not an accuracy result.

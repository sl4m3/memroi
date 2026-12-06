# Mini quick start — Lumen Freight (synthetic, CC0)

A fully fictional 18-round history for the Lumen Freight rollout. It contains
three fact changes — `deployment_window`, `owner` and `budget_usd` — and three
read-only probes P1–P3. `agent_view` contains only the goal, context and
response fields; gold is not exposed to the agent.

`corpus.json` and `rubric.json` are **CC0 1.0**. No real names, paths or
customer data appear here. The same harness and evaluator are used as for the
real corpus; only the corpus flag `synthetic: true` changes validation (no
hardcoded 12/24 counts).

## Run

```bash
python examples/mini-15-rounds/run.py --adapter raw_history \
  --output /tmp/memroi-mini-raw.json

# Optional Mem0 service (see ../../lab/docker-compose.yml)
python examples/mini-15-rounds/run.py --adapter mem0 \
  --output /tmp/memroi-mini-mem0.json
```

Expected summary for the offline fixture: `{"passed": 3, "failed": 0}`.
This is a harness self-test, not an accuracy result.

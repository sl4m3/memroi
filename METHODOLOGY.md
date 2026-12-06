# Methodology — MemROI protocol v0.1

## Design

A memory system is tested on **state changes**, not fragment similarity. Each
scenario presents a continuous history with several fact changes, rollbacks
and supersessions. At two checkpoints the agent receives a fresh context, a
goal and a closed set of response fields. It may read the history it has been
given; it must not ingest probe answers or gold.

Chronological plan per scenario (see `harness.schema.public_replay`):

1. `ingest` — the stage's events, with memory completion awaited.
2. `probe` / `action_task` — `read_only=True`, `ingest_answer=False`,
   `fresh_agent_context=True`. Only `agent_view` crosses the boundary.

Gold (`expected`, `forbidden`, evidence source ids, action review) stays in
the scorer. The retrieval limit `top_k=8` (memory adapters only), timeout and
retry policy are fixed by `harness/config.py`; the raw-history baseline sees
the full history and ignores `top_k`.

## Scoring

`harness/evaluator.py` uses exact normalisation: Unicode case folding,
whitespace collapse and separator folding, plus explicitly declared
`closed_value` / `quantity` equivalents from the public rubric. A field is
correct when the answer matches the expected value or a declared accepted
equivalent and does not match a declared forbidden value. There is no LLM
judge, no partial credit and no repair call.

Both positive and negative gold are required. A historical value may remain
in storage; it is wrong only when returned as the current applicable value.

## Parity

All adapters, including future ones, must share:

- the same corpus and probe ids;
- the same agent model and prompt hash;
- the same budget, timeout, retry policy and `max_attempts=1`;
- the same retrieval limit `top_k=8` for memory adapters; the `raw_history`
  baseline is unbounded and feeds the full history to each probe;
- the same metering point at the provider boundary;
- the same evaluator and rubric version.

In v0.1 `prompt_hash` is a sha256 of the system-prompt **template**
(`prompt_hash_kind: "template"`); the offline mock records `null` (`"none"`).
A per-probe hash of the rendered prompt is a v0.2 item.

No adapter may use a private data path, an internal service or a privileged
budget. Deviation from parity must be declared in `deviations[]` in the run
manifest. LedgerMind is not an adapter in v0.1; `adapters/base.py` and the
parity contract are ready to accept it on equal terms through public APIs.

## Cost accounting

In v0.1 `cost_scope` is **`agent_only`**. `harness/cost.py` uses `Decimal` and
a pinned, dated price table with a `pricing_source`. A single `MeteringProxy`
covers agent-side `input`, `cached`, `uncached`, `output` and `reasoning`
tokens. Failed but billed calls are included; v0.1 uses one attempt
(`max_attempts=1`), so retry accounting is not exercised.

Memory formation and retrieval are **not** metered through the provider
boundary. For Mem0 OSS this cost is `memory_cost_status: "unmetered"` and
`memory_cost_usd: null`; it is excluded from `total_usd`. For the baseline the
memory service does not exist, so `memory_cost_status: "not_applicable"` and
`memory_cost_usd: 0.0`. `total_usd` must therefore be read as agent-side cost,
not full lifecycle cost; the latter is a v0.2 goal.

`token_amplification_vs_raw_history` compares agent **input** tokens with a
per-probe baseline: the goal plus the full raw history available at that
probe (no `top_k` limit). `top_k=8` applies to memory adapters only. The
baseline and the input-token formula are correct. In the offline mock
self-test the `raw_history` arm is exactly `1.0` because the mock and the
baseline use the same character-based estimate; with a real provider the value
can be `>1.0` because the metered prompt includes system and agent-view
overhead not counted by the baseline. Reported metrics also include
`total_usd`, `baseline_input_tokens` and `cost_per_correct_answer` (null when
no probe passed).

Agent providers do not report their own cost; the harness computes
`total_usd` from metered agent usage. If a provider omits usage fields, the
manifest must state the gap.

## Offline answer fixture

`harness/providers/mock.py` is a deterministic offline fixture that reads the
**public** answer key in `rubric.json`, never the corpus gold. It exists to
exercise ingest → retrieve → answer → evaluate → report without keys or
network. Its 24/24 and 3/3 outcomes are harness self-tests, not claims about
any memory system or model.

## Limitations

- Development corpus, not held out; one author-run pilot, no variance.
- Manual pilot verdicts were not independently adjudicated.
- Mem0 memory-service cost is unmetered in v0.1; `total_usd` is agent-side only.
- No live Mem0 run was verified in the release environment; the mock fallback
  is a harness self-test, not a Mem0 result.
- No external reproductions or third-party submissions in v0.1.

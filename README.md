# MemROI

An open benchmark for agent memory: does it hold the **current** state of
work, and does it cost less than putting the raw history into context?

## The question

Agent memory is useful only if (a) it preserves the current applicable state
rather than an old draft, and (b) it costs less than simply placing the raw
history in context. A memory system that is accurate but expensive, or cheap
but stale, fails the question.

## Three axes

Every adapter is measured on the same three axes, with no exceptions and no
privileged paths:

1. **Current-state accuracy** — correctness of the current applicable value
   after changes, rollbacks and supersession.
2. **Total lifecycle cost** (v0.1: agent-side provider-reported cost;
   memory-service cost unmetered for Mem0) — in USD, from one metering point
   at the provider boundary.
3. **ROI** — `cost per correct answer` and `token amplification` relative to
   `raw history` as the baseline.

Unlike retrieval or QA benchmarks, this tests value changes and supersession.
An old value may remain in the history; it must not be returned as current.
Probes are typed `expected` / `forbidden` fields scored by exact normalisation,
not by an LLM judge.

## The real corpus

Primary input: `data/memory-lifecycle-2026-11-22/`.

- **12 scenarios**, **24 probes**, **73 checked fields**
- **323 source rounds (3351 event rows in schema v3)**
- **1240 source messages**, **5 sessions**

It is a real continuous-history corpus published with minimal redaction under
CC BY 4.0. Four coverage groups: identity, knowledge evolution, execution,
delivery. Two checkpoints per scenario. The public `rubric.json` shares the
exact probe IDs with the corpus.

## What is measured

- Current/applicable field values after fact changes.
- Agent-side, provider-reported token usage, priced with a pinned, dated
  table and `Decimal` arithmetic. v0.1 does not meter memory-service calls.
  Mem0 OSS does not report formation/retrieval usage through the harness
  boundary, so its memory cost is `memory_cost_status: "unmetered"` and
  excluded from `total_usd`. Adapter-reported memory usage is a v0.2 item.
- Failed billed calls are included; v0.1 uses one attempt (`max_attempts=1`),
  so retry accounting is not exercised.
- `cost_per_correct_answer` and `token_amplification_vs_raw_history`, where
  amplification compares agent input tokens to the per-probe raw-history
  baseline.

## Raw history baseline

The baseline supplies the **full history accumulated up to the probe**, not a
sliding window. `top_k=8` is a retrieval limit for memory adapters; it does
not apply to the baseline, and `memory_cost_status` for `raw_history` is
`not_applicable`. In the offline mock self-test, `raw_history` gives exactly
`1.0` for `token_amplification_vs_raw_history` because the mock and the
baseline use the same character-based token estimate. With a real provider the
value can be `>1.0`: the metered prompt includes system and agent-view
overhead that the baseline estimate does not count. The baseline and the
input-token formula are correct; this is not a metric error.

## What is not measured

- Open-ended prose quality or general helpfulness.
- Latency, throughput, storage footprint or recall on a held-out set.
- Semantic similarity of retrieved fragments.
- Tool-call trajectory/action-execution quality: v0.1 scores the recorded
  field values, not the trajectory.
- Independent human adjudication or repeated-run variance (v0.1).
- Any commercial product's internal, non-public behaviour.

A deterministic offline answer fixture exists to exercise the harness; its
24/24 and 3/3 results are **harness self-tests**, not accuracy results.

## Quick start

Requires Python 3.10+. The core has no mandatory third-party dependencies.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e .   # optional; offline installs may fail — run from the source tree
python tools/redact_corpus.py --check

# 1. Real corpus, baseline adapter (offline, no keys)
python harness/runner.py \
  --corpus data/memory-lifecycle-2026-11-22/corpus.json \
  --rubric data/memory-lifecycle-2026-11-22/rubric.json \
  --adapter raw_history --output /tmp/memroi-real-raw.json

# 2. Synthetic quick start (CC0, no real data)
python examples/mini-15-rounds/run.py --adapter raw_history \
  --output /tmp/memroi-mini-raw.json

# 3. Mem0 through the compose stack in lab/ (optional, needs Docker)
cd lab && cp .env.example .env
# Fill OPENAI_API_KEY, JWT_SECRET and ADMIN_API_KEY in lab/.env first:
# the <set-...> placeholders will not start the service.
docker compose up -d && ./scripts/wait_mem0.sh && cd ..
python examples/mini-15-rounds/run.py --adapter mem0 \
  --output /tmp/memroi-mini-mem0.json
cd lab && docker compose down
```

`pip install -e .` is optional: the core and tests are standard library only,
so every command above also works by running Python from the source tree.
`raw_history` needs no keys. The `mem0` adapter is a thin standard-library
HTTP client: it sends the runtime key as `X-API-Key`, read from
`MEMROI_MEM0_API_KEY` (never committed). The compose stack sets
`AUTH_DISABLED=false` in `lab/.env.example`, so the service requires a key:
set `MEMROI_MEM0_API_KEY` to the key configured for the service.
`OPENAI_API_KEY` there belongs to the Mem0 service, not to this harness.
A live Mem0 run was **not** verified in this environment (no service image or
key): if the service or a key is
unavailable, `MEMROI_MEM0_MOCK=1` uses an in-process fallback and the report
is labelled `adapter_mode: "fallback"`. A fallback run is **not** a Mem0
result.

## Minimal redaction policy

Two rules only: an absolute home-directory username becomes `<user>`, and a
real live secret (if found, after rotation) becomes `<secret>`. Paths, ids,
errors, tool-call fragments, long contexts, technical names, the court
template and the client-site example are preserved. See `REDACTION.md` and
`DATA_PROVENANCE.md`; `python tools/redact_corpus.py --check` verifies the
result offline.

## Charitable purpose & independence

MemROI is built for open research and public-interest evaluation of agent
memory. It is not a purchase funnel. The harness, protocol, real corpus,
synthetic corpus and docs are independently usable without acquiring any
commercial product. No arm is given privileged budgets, data paths or
metrics. Licensing follows open-source code plus Creative Commons content;
see `LICENSING.md`.

## Author & Disclosure

Stanislav — owner of the project. The author maintains LedgerMind; one
archived pilot arm uses it. This conflict of interest is disclosed in
`GOVERNANCE.md`. The pilot is the author's run and is not a leaderboard.

## Limitations

- Real corpus is a development set, not held out; consent is documented by
  the author, without independent privacy review.
- One run per arm in the archive; no variance, no external reproduction.
- No public leaderboard in v0.1; no claims of an "industry standard".
- The offline answer fixture is a harness test, not a model evaluation.
- `total_usd` is agent-side only; Mem0 memory formation/retrieval cost is
  unmetered and excluded. Full lifecycle cost is deferred to v0.2.
- Mem0 service-side details depend on the upstream stack and version; a live
  Mem0 run was not verified in this release environment.

## Roadmap

- **v0.1** — real corpus, harness, `raw_history`, Mem0, synthetic quick start,
  redaction, provenance, docs.
- **v0.2** — additional adapters and a public run on the published corpus.
- **v1.0** — held-out split, independent maintainers, advisory board,
  external reproductions and variance.

## Archive appendix

The internal pilot is archived at
`results/pilot-2026-11-22/README.md` with the banner
**Internal pilot, author's run, not a leaderboard**. Its archived chart is
`results/pilot-2026-11-22/accuracy-vs-cost.svg`. It is not the headline table
of this README.

## Licensing

Code Apache-2.0; docs, results and the real corpus CC BY 4.0; synthetic
example CC0 1.0. Trademark and third-party notes in `LICENSING.md` and
`THIRD_PARTY_NOTICES.md`.

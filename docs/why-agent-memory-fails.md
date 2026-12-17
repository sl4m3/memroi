# Why agent memory fails on real coding sessions

*Notes from MemROI v9-season1: 12 memory systems and 3 baselines, 5 repeats each, on 5 real coding sessions.*

Disclosure first: I maintain LedgerMind, one of the systems in this benchmark. That is why every run bundle, trace archive and adapter is public, and why the cost numbers below are recomputed from recorded calls rather than taken from anyone's bill.

## The question

An agent memory has one job: give the agent the *current* state of the work (the decision that replaced the old one, the renamed path, the fixed bug) for less than pasting the whole history back into context.

MemROI scores both on the same runs: 24 probes over 5 real coding sessions, 110 checked fields, and the cost of building the memory and of answering with it, priced with an empty provider cache.

## Finding 1: raw history is still the accuracy ceiling

Replaying the full history scored 109.2 of 110 fields. The best memory systems came close (claude-mem 107.0, LedgerMind 105.4, LangMem 103.2), and the rest spread from 92.2 (Honcho) down to 23.6 (Memobase).

None beat raw history. A memory is a compression bet: some loss, hopefully for less money.

## Finding 2: most memories cost more per run than the history they replace

Replaying raw history cost $0.244 per run at simulated empty-cache prices. Nine of the twelve external memory systems cost more than that per run, once the LLM calls they make to build memory are counted. Only Hindsight ($0.239), mem0 ($0.039) and Memobase ($0.068) came in under it.

The extreme case is Supermemory Local with its official Codex plugin: on average 42.2M extraction prompt tokens per run (36.9M to 47.6M across 5 runs) over about 773 extraction calls, for $1.06 per run. That is the price of building memory for five sessions.

Memories do win on the agent side: every memory arm made the agent's own calls far cheaper (at most $0.057 per run against $0.244). Whether that pays off depends on how often you reuse what you built, so MemROI reports build cost and agent cost separately.

## Finding 3: a wrong answer is worse than "I don't know"

MemROI separates fields a system got wrong from fields it left unknown. The two failure modes look very different:

- Memobase mostly said nothing: 83.6 of 110 fields unknown.
- Supermemory answered a lot, but gave a wrong value for 29 fields on average.
- The plain SQLite FTS5 keyword-search baseline got 9 fields wrong on average.

A stale fact the agent acts on costs more than a gap it has to fill, so the index weights a wrong field more than an unknown one (λ = 10 by default, adjustable on the leaderboard).

## Finding 4: your provider's cache can halve the price you think you measured

The same raw-history runs cost $0.124 on average on the provider's bill, about half the $0.244 empty-cache price. The cache is shared within an account: on 2026-12-13 a fresh per-run cache key still came back with 9,716 of 9,765 prompt tokens cached on the very first extraction call.

A benchmark that reports billed cost partly measures run order. MemROI recomputes every price from recorded calls with an empty cache and publishes both numbers.

## Finding 5: adapters are part of the result

After the first publication we found a bug in our own Honcho adapter (search scope and peer/session semantics). The re-run moved Honcho from 90.8 to 92.2 fields and its index from 17.2 to 24.6, a 43.5% change, without touching Honcho itself.

A score is a score of the system *and* its integration. Each arm runs what its developer ships (their defaults, local install only), every deviation is declared in its config, and the adapters are in the repo for their authors to check.

## Limits

One run is not a result: across five repeats Cognee ranged from 57 to 73 fields and Memobase from 13 to 33. The top three on the index (LedgerMind, LangMem, claude-mem) overlap across repeats, and at λ = 20 claude-mem is first instead of LedgerMind, so treat them as a cluster. One corpus, five sessions, one reviewer for gold labels, and the judge audit was done by a second model, not a human (93.5% agreement, Cohen's κ 0.84).

Everything is here: repo [sl4m3/memroi](https://github.com/sl4m3/memroi), bundles in the HF dataset `memroi/memroi-benchmark`, leaderboard Space `memroi/memroi-leaderboard`. If you maintain one of these systems and think your adapter is wrong, please open an issue.

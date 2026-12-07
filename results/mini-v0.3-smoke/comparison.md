# MemROI Experiment Comparison

- Arms compared: `6`
- Cross-arm parity: `PASS`

## Summary Leaderboard

| Adapter | Probes | Fields | Model Total USD | Actual USD | Billed Delta | Scope | Parity | Verified |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ledgermind (5.0.0) | 3/3 (100.0%) | 3/3 | $0.003126 | $0.003169 | $0.002755 | agent+memory | non-parity | PASS |
| cognee (1.6.10) | 3/3 (100.0%) | 3/3 | $0.004304 | $0.004156 | $0.002279 | agent+memory | non-parity | PASS |
| mem0 (2.0.18) | 3/3 (100.0%) | 3/3 | $0.005030 | $0.004971 | $0.003489 | agent+memory | parity | PASS |
| reme (0.4.2.3) | 3/3 (100.0%) | 3/3 | $0.006500 | $0.005665 | $0.005197 | agent+memory | non-parity | PASS |
| hindsight (1.2.3) | 3/3 (100.0%) | 3/3 | $0.007719 | $0.007223 | $0.001755 | agent+memory | non-parity | PASS |
| supermemory_local (0.0.9) | 1/3 (33.3%) | 1/3 | $0.003825 | $0.003477 | $0.002276 | agent+memory | non-parity | PASS |

## Cost, Token, and Latency Breakdown

| Adapter | Agent USD | Memory LLM USD | Embed USD | Agent Tokens | Memory LLM Tokens | Amp vs Raw | Ingest Total (ms) | Retrieve p50 (ms) | Answer p50 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ledgermind | $0.000928 | $0.002198 | $0.000000 | 5,736 | 26,207 | 5.03x | 50299.3 | 194.2 | 5665.0 |
| cognee | $0.000967 | $0.003337 | $0.000000 | 9,400 | 42,459 | 10.34x | 30828.0 | 128.4 | 2569.5 |
| mem0 | $0.000715 | $0.004295 | $0.000019 | 3,715 | 49,561 | 3.21x | 23019.4 | 1013.5 | 2872.1 |
| reme | $0.000678 | $0.005822 | $0.000000 | 4,482 | 94,024 | 4.11x | 94414.1 | 16.0 | 4808.3 |
| hindsight | $0.000835 | $0.006884 | $0.000000 | 5,607 | 94,647 | 5.21x | 51207.8 | 28.1 | 4556.1 |
| supermemory_local | $0.000940 | $0.002885 | $0.000000 | 4,055 | 49,317 | 2.62x | 112562.2 | 40.4 | 6244.1 |

## Error Taxonomy

| Adapter | Passed | Stale Forbidden | Incorrect Fields | Invalid Answers | Protocol Repairs |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ledgermind | 3/3 | 0 | 0 | 0 | 0 |
| cognee | 3/3 | 0 | 0 | 0 | 0 |
| mem0 | 3/3 | 0 | 0 | 0 | 0 |
| reme | 3/3 | 0 | 0 | 0 | 0 |
| hindsight | 3/3 | 0 | 0 | 0 | 0 |
| supermemory_local | 1/3 | 1 | 2 | 0 | 0 |

## Visual Charts

- ![Accuracy vs Cost](accuracy-vs-cost.svg)
- ![Cost Breakdown](cost-breakdown.svg)
- ![Token Breakdown](token-breakdown.svg)
- ![Latency Profile](latency-profile.svg)
- ![Error Taxonomy](error-taxonomy.svg)

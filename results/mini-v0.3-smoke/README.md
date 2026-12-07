# Live v0.3.0 Smoke Verification (`examples/mini-15-rounds`)

> **Scope note:** This directory contains end-to-end live `memroi-0.3` station
> smoke bundles on the CC0 synthetic 6-round / 3-probe suite
> (`examples/mini-15-rounds`), run through `ServiceMeteringProxy` with
> `meta/muse-ember`. It is an operational and metering verification artifact —
> **not** a full benchmark leaderboard (`examples/mini-15-rounds` is a small
> 3-probe suite). Full 323-round / 24-probe real-corpus runs (`repeats >= 3`) are
> scheduled for the full benchmark phase.

## What was verified

- **6 live memory services metered end-to-end:** `ledgermind` (`5.0.0`),
  `cognee` (`1.6.10`), `mem0` (`2.0.18`), `reme` (`0.4.2.3`), `hindsight`
  (`1.2.3`), and `supermemory_local` (`0.0.9`).
- **Two remaining adapters excluded on this host:** `claude_mem` (`bun` runtime
  absent on host) and `zep` (`zep` binary / Docker image `0.27.2` absent on
  host).
- **Cross-arm parity:** `PASS` across agent model (`meta/muse-ember`), reasoning
  effort, corpus/rubric SHA-256 digests, `action_loop`, and `round` ingest
  granularity.
- **Metering boundary:** Every arm ran with `ServiceMeteringProxy` + Identity
  Firewall (`cost_scope: "agent+memory"`, `memory_cost_status: "proxy_metered"`,
  `metering_point: "provider_boundary+service_proxy"`) and OpenRouter key-usage
  delta reconciliation (`billing.json`).
- **Artifacts included:** `arms/<adapter>/` (`manifest.json`, `metrics.json`,
  `probes.jsonl`, `calls.jsonl`, `billing.json`), [comparison.md](comparison.md),
  `comparison.json`, and 5 SVG charts (`accuracy-vs-cost.svg`,
  `cost-breakdown.svg`, `token-breakdown.svg`, `latency-profile.svg`,
  `error-taxonomy.svg`).

## Independent verification

```bash
python3 -m harness.cli verify-bundle results/mini-v0.3-smoke/arms/
python3 -m harness.cli compare results/mini-v0.3-smoke/arms/ --output /tmp/memroi-mini-cmp/
```

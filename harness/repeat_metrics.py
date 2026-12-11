"""Repeat-run reliability metrics (pass^k, pass@k) over action bundles.

One run of a stochastic agent is a single sample. Repeating the same
configuration ``n`` times and reporting how often a probe passes in *every*
one of ``k`` tries (pass^k, as in tau-bench) shows how reliable an arm is,
not just how lucky its best run was. pass@k (passes in *at least one* of k
tries) is reported next to it for contrast.

Both use the unbiased estimators over ``n`` trials with ``c`` passes per
probe: pass^k = C(c, k) / C(n, k) and pass@k = 1 - C(n - c, k) / C(n, k),
averaged over probes.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Mapping, Sequence
from math import comb
from pathlib import Path
from typing import Any

REPEAT_METRICS_VERSION = "repeat-metrics-v1"


def pass_hat_k(n: int, c: int, k: int) -> float:
    if not 0 < k <= n or not 0 <= c <= n:
        raise ValueError("need 0 < k <= n and 0 <= c <= n")
    return comb(c, k) / comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    if not 0 < k <= n or not 0 <= c <= n:
        raise ValueError("need 0 < k <= n and 0 <= c <= n")
    return 1.0 - comb(n - c, k) / comb(n, k)


def probe_outcomes(bundle: Path, *, literal: bool = False) -> dict[str, bool]:
    """Pass/fail per probe in one arm bundle (judged, or literal-only)."""

    outcomes: dict[str, bool] = {}
    path = Path(bundle) / "probes.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        evaluation = row.get("evaluation") or {}
        if literal and isinstance(evaluation.get("literal"), Mapping):
            passed = bool(evaluation["literal"].get("success"))
        else:
            passed = bool(evaluation.get("success"))
        outcomes[str(row.get("probe_id"))] = passed
    return outcomes


def summarize(trials: Sequence[Mapping[str, bool]]) -> dict[str, Any]:
    """pass^k / pass@k for k = 1..n plus the spread of per-run pass rates."""

    n = len(trials)
    if n == 0:
        raise ValueError("no trials")
    probes = sorted(set().union(*(set(t) for t in trials)))
    missing = [p for p in probes if any(p not in t for t in trials)]
    if missing:
        raise ValueError(f"probes missing from some repeats: {missing[:5]}")
    passes = {p: sum(bool(t[p]) for t in trials) for p in probes}
    rates = [sum(bool(v) for v in t.values()) / len(t) for t in trials]
    result: dict[str, Any] = {
        "trials": n,
        "probes": len(probes),
        "pass_rate_per_run": [round(r, 4) for r in rates],
        "pass_rate_mean": round(statistics.fmean(rates), 4),
        "pass_rate_stdev": round(statistics.stdev(rates), 4) if n > 1 else 0.0,
        "pass_hat_k": {},
        "pass_at_k": {},
        "always_pass": sum(c == n for c in passes.values()),
        "never_pass": sum(c == 0 for c in passes.values()),
        "flaky": sorted(p for p, c in passes.items() if 0 < c < n),
    }
    for k in range(1, n + 1):
        result["pass_hat_k"][str(k)] = round(
            statistics.fmean(pass_hat_k(n, c, k) for c in passes.values()), 4
        )
        result["pass_at_k"][str(k)] = round(
            statistics.fmean(pass_at_k(n, c, k) for c in passes.values()), 4
        )
    return result


def repeat_report(
    out_dir: Path, run_names: Sequence[str], arms: Sequence[str]
) -> dict[str, Any]:
    """Aggregate ``out_dir/<run>/<arm>`` bundles of repeated runs."""

    report: dict[str, Any] = {
        "version": REPEAT_METRICS_VERSION,
        "runs": list(run_names),
        "arms": {},
    }
    for arm in arms:
        bundles = [Path(out_dir) / name / arm for name in run_names]
        judged = [probe_outcomes(b) for b in bundles]
        entry: dict[str, Any] = {"judged": summarize(judged)}
        literal = [probe_outcomes(b, literal=True) for b in bundles]
        if literal != judged:
            entry["literal_only"] = summarize(literal)
        report["arms"][arm] = entry
    return report

"""Cross-arm summary of one run: accuracy, cost and cost per correct answer.

The benchmark's question is whether a memory system pays for itself, so
the summary puts each arm's accuracy next to what it cost and compares
both with ``raw_history`` (the whole history in context), the reference
any memory system has to beat on cost without losing accuracy.

Every number is read from the arms' ``metrics.json``; nothing is
re-estimated. ``cost_usd`` is what the budget guard settled for the arm
(agent and judge calls, plus memory-system calls where the memory cost
is metered). ROI figures (cost per passed probe / per correct field
and the vs-raw-history cost ratio) are computed from the agent share
only (``costs.cost_agent_usd``; legacy bundles without it fall back to
total minus judge and metered memory), so judging an arm never makes
the arm itself look more expensive. ``cost_complete`` is false when
the arm's own metrics say memory calls were not priced (mem0's
extraction calls today), so a cheaper-looking arm is never silently
compared on partial cost. Local infrastructure (embedding and
reranker servers) is not priced in any arm.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

REFERENCE_ARM = "raw_history"
SUMMARY_VERSION = 1
COMPLETE_COST_STATUSES = frozenset(
    {
        "not_applicable",
        "metered_proxy",
        "metered_gateway_jev_telemetry",
        "metered_generation_gate",
    }
)
METERED_COST_STATUSES = frozenset(
    {"metered_proxy", "metered_gateway_jev_telemetry", "metered_generation_gate"}
)


def _ratio(value: float | None, base: float | None) -> float | None:
    if value is None or base in (None, 0):
        return None
    return round(value / base, 4)


def _per(cost: float, count: int) -> float | None:
    return round(cost / count, 8) if count else None


def arm_row(metrics: Mapping[str, Any]) -> dict[str, Any]:
    statuses = metrics.get("field_statuses") or {}
    fields_total = sum(len(item) for item in statuses.values())
    probes_total = int(metrics.get("probes_total") or 0)
    probes_passed = int(metrics.get("probes_passed") or 0)
    fields_correct = int(metrics.get("fields_correct") or 0)
    costs = metrics.get("costs") or {}
    cost = float(costs.get("cost_usd") or 0.0)
    judge_block = (
        metrics.get("judge") if isinstance(metrics.get("judge"), Mapping) else {}
    )
    judge_cost = float(
        costs.get("cost_judge_usd")
        if costs.get("cost_judge_usd") is not None
        else (judge_block.get("cost_usd") or 0.0)
    )
    if costs.get("cost_agent_usd") is not None:
        agent_cost = float(costs["cost_agent_usd"])
    elif costs.get("agent_and_judge_cost_usd") is not None:
        agent_cost = float(costs["agent_and_judge_cost_usd"]) - judge_cost
    else:
        agent_cost = cost - judge_cost - float(costs.get("memory_cost_usd") or 0.0)
    agent_cost = round(max(0.0, agent_cost), 8)
    status = str(costs.get("memory_cost_status") or "")
    memory_extraction = metrics.get("memory_extraction") or {}
    if status in METERED_COST_STATUSES and not memory_extraction.get(
        "metering_complete", False
    ):
        status = f"{status}_incomplete"
    row = {
        "arm": metrics.get("arm"),
        "probes_total": probes_total,
        "probes_passed": probes_passed,
        "probe_accuracy": round(probes_passed / probes_total, 4)
        if probes_total
        else None,
        "fields_total": fields_total,
        "fields_correct": fields_correct,
        "field_accuracy": round(fields_correct / fields_total, 4)
        if fields_total
        else None,
        "cost_usd": round(cost, 8),
        "cost_agent_usd": agent_cost,
        "cost_judge_usd": round(judge_cost, 8),
        "memory_cost_usd": costs.get("memory_cost_usd"),
        "memory_cost_status": status,
        "cost_complete": status in COMPLETE_COST_STATUSES,
        # ROI: agent spend only — judge (and metered memory) excluded.
        "cost_per_passed_probe_usd": _per(agent_cost, probes_passed),
        "cost_per_correct_field_usd": _per(agent_cost, fields_correct),
        "memory_injection_tokens": metrics.get("memory_injection_tokens"),
        "agent_tokens": (metrics.get("tokens") or {}).get("agent"),
        "provider_calls": metrics.get("provider_calls"),
    }
    judge = metrics.get("judge")
    if isinstance(judge, Mapping):
        row["judge_upgraded_fields"] = judge.get("upgraded")
        row["judge_cost_usd"] = judge.get("cost_usd")
    return row


def summarize_run(run_dir: str | Path) -> dict[str, Any]:
    root = Path(run_dir)
    rows = []
    for metrics_path in sorted(root.glob("*/metrics.json")):
        rows.append(arm_row(json.loads(metrics_path.read_text(encoding="utf-8"))))
    if not rows:
        raise FileNotFoundError(f"{root}: no <arm>/metrics.json")
    reference = next((row for row in rows if row["arm"] == REFERENCE_ARM), None)
    for row in rows:
        if reference is None:
            continue
        row["vs_raw_history"] = {
            "field_accuracy_delta": (
                None
                if row["field_accuracy"] is None or reference["field_accuracy"] is None
                else round(row["field_accuracy"] - reference["field_accuracy"], 4)
            ),
            "probes_passed_delta": row["probes_passed"] - reference["probes_passed"],
            "cost_ratio": _ratio(row["cost_agent_usd"], reference["cost_agent_usd"]),
            "comparable": bool(row["cost_complete"] and reference["cost_complete"]),
        }
    return {
        "summary_version": SUMMARY_VERSION,
        "run": root.name,
        "reference_arm": REFERENCE_ARM if reference is not None else None,
        "arms": rows,
    }


def _fmt(value: Any, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def render_table(summary: Mapping[str, Any]) -> str:
    header = (
        f"{'arm':<14}{'probes':>9}{'fields':>9}{'cost $':>11}"
        f"{'$/probe':>11}{'$/field':>11}{'vs raw $':>10}"
    )
    lines = [header]
    for row in summary["arms"]:
        versus = row.get("vs_raw_history") or {}
        ratio = _fmt(versus.get("cost_ratio"), ".2f")
        if versus and not versus.get("comparable"):
            ratio += "*"
        lines.append(
            f"{row['arm']:<14}"
            f"{row['probes_passed']:>4}/{row['probes_total']:<4}"
            f"{row['fields_correct']:>4}/{row['fields_total']:<4}"
            f"{_fmt(row['cost_usd'], '.4f'):>11}"
            f"{_fmt(row['cost_per_passed_probe_usd'], '.4f'):>11}"
            f"{_fmt(row['cost_per_correct_field_usd'], '.4f'):>11}"
            f"{ratio:>10}"
        )
    if any(not row["cost_complete"] for row in summary["arms"]):
        lines.append(
            "* memory cost not fully priced for this arm; cost is a lower bound"
        )
    return "\n".join(lines)

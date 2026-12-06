"""Pinned, provider-reported cost accounting with Decimal arithmetic.

Agent calls are metered at the provider boundary. In v0.1 that was the only
metering point (``cost_scope: "agent_only"``); since v0.2 an adapter may also
report memory-side token ``Usage`` through ``drain_usage()``. The harness —
never the adapter — converts that usage to USD with the same pinned price
table. Without reported usage the memory cost stays ``unmetered``; the
raw-history baseline is ``not_applicable``. Failed but billed calls are
included in usage. Systems never report their own cost.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Iterable

PRICE_DATE = "2026-12-01"
PRICING_SOURCE = (
    "MemROI pinned reference price table, USD per 1M tokens; "
    "illustrative rates, not a vendor quote"
)


@dataclass
class PriceTable:
    """Synthetic reference rates, pinned for reproducible comparisons."""

    as_of: str = PRICE_DATE
    pricing_source: str = PRICING_SOURCE
    input: Decimal = Decimal("2.50")
    cached_input: Decimal = Decimal("0.25")
    output: Decimal = Decimal("10.00")
    reasoning: Decimal = Decimal("10.00")

    def as_dict(self) -> dict[str, str]:
        return {
            "as_of": self.as_of,
            "pricing_source": self.pricing_source,
            "input_usd_per_million": str(self.input),
            "cached_input_usd_per_million": str(self.cached_input),
            "output_usd_per_million": str(self.output),
            "reasoning_usd_per_million": str(self.reasoning),
        }


@dataclass
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    uncached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    successful_calls: int = 0
    failed_calls: int = 0

    def add(self, other: "Usage") -> "Usage":
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_input_tokens=self.cached_input_tokens + other.cached_input_tokens,
            uncached_input_tokens=self.uncached_input_tokens
            + other.uncached_input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            successful_calls=self.successful_calls + other.successful_calls,
            failed_calls=self.failed_calls + other.failed_calls,
        )

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.reasoning_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "successful_calls": self.successful_calls,
            "failed_billed_calls": self.failed_calls,
            "total_tokens": self.total_tokens,
        }


def total_usage(usages: Iterable[Usage]) -> Usage:
    result = Usage()
    for usage in usages:
        result = result.add(usage)
    return result


def usage_cost(usage: Usage, prices: PriceTable | None = None) -> Decimal:
    table = prices or PriceTable()
    uncached = usage.uncached_input_tokens or max(
        0, usage.input_tokens - usage.cached_input_tokens
    )
    return (
        Decimal(uncached) * table.input
        + Decimal(usage.cached_input_tokens) * table.cached_input
        + Decimal(usage.output_tokens) * table.output
        + Decimal(usage.reasoning_tokens) * table.reasoning
    ) / Decimal(1_000_000)


def _money(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.00000001")))


def cost_summary(
    usages: Iterable[Usage],
    *,
    passed: int,
    failed: int,
    baseline_tokens: int | None = None,
    prices: PriceTable | None = None,
    cost_scope: str | None = None,
    memory_usage: Usage | None = None,
    memory_cost_usd: float | None = None,
    memory_cost_status: str | None = None,
) -> dict[str, Any]:
    """Produce the JSON-serialisable cost block of a run report.

    ``baseline_tokens`` is the sum, over all probes, of the goal plus the full
    raw history available at that probe. Amplification compares agent
    **input** tokens to that baseline (not total tokens including output and
    reasoning). In the offline mock self-test the raw-history arm is 1.0
    because the mock and the baseline use the same character estimate; with a
    real provider it can exceed 1.0 because of prompt overhead.

    ``total_usd`` stays agent-side cost: memory cost is always a separate
    field. If ``memory_usage`` is supplied, the harness computes
    ``memory_cost_usd`` from it and defaults the scope/status to
    ``agent+memory`` / ``adapter_reported``. Without it the defaults are
    ``agent_only`` / ``unmetered``; an explicit ``memory_cost_usd=0.0`` is
    kept only for the raw-history ``not_applicable`` case.
    """
    table = prices or PriceTable()
    usage = total_usage(usages)
    total = usage_cost(usage, table)
    per_correct = _money(total / Decimal(passed)) if passed else None
    amplification = (
        Decimal(usage.input_tokens) / Decimal(baseline_tokens)
        if baseline_tokens
        else Decimal(0)
    )
    if memory_usage is not None:
        memory_usage_dict: dict[str, int] | None = memory_usage.as_dict()
        memory_cost_usd = _money(usage_cost(memory_usage, table))
        if cost_scope is None:
            cost_scope = "agent+memory"
        if memory_cost_status is None:
            memory_cost_status = "adapter_reported"
    else:
        memory_usage_dict = None
        if cost_scope is None:
            cost_scope = "agent_only"
        if memory_cost_status is None:
            memory_cost_status = "unmetered"
    return {
        "total_usd": _money(total),
        "cost_per_correct_answer_usd": per_correct,
        "token_amplification_vs_raw_history": float(
            amplification.quantize(Decimal("0.000001"))
        ),
        "baseline_input_tokens": baseline_tokens or 0,
        "cost_scope": cost_scope,
        "memory_usage": memory_usage_dict,
        "memory_cost_usd": memory_cost_usd,
        "memory_cost_status": memory_cost_status,
        "pricing_source": table.pricing_source,
        "price_date": table.as_of,
        "passed": passed,
        "failed": failed,
        "usage": usage.as_dict(),
        "prices": table.as_dict(),
    }

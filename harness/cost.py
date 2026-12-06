"""Pinned, provider-reported cost accounting with Decimal arithmetic.

In v0.1 the single metering point covers agent-side calls only
(``cost_scope: "agent_only"``). Memory-service calls are not reported through
the provider boundary, so their cost is ``unmetered`` for Mem0 and
``not_applicable`` for the raw-history baseline. Failed but billed calls are
included. Systems never report their own cost.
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
    cost_scope: str = "agent_only",
    memory_cost_usd: float | None = None,
    memory_cost_status: str = "unmetered",
) -> dict[str, Any]:
    """Produce the JSON-serialisable cost block of a run report.

    ``baseline_tokens`` is the sum, over all probes, of the goal plus the full
    raw history available at that probe. Amplification compares agent
    **input** tokens to that baseline (not total tokens including output and
    reasoning), so the raw-history arm is 1.0 by construction.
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
    return {
        "total_usd": _money(total),
        "cost_per_correct_answer_usd": per_correct,
        "token_amplification_vs_raw_history": float(
            amplification.quantize(Decimal("0.000001"))
        ),
        "baseline_input_tokens": baseline_tokens or 0,
        "cost_scope": cost_scope,
        "memory_cost_usd": memory_cost_usd,
        "memory_cost_status": memory_cost_status,
        "pricing_source": table.pricing_source,
        "price_date": table.as_of,
        "passed": passed,
        "failed": failed,
        "usage": usage.as_dict(),
        "prices": table.as_dict(),
    }

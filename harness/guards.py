"""Budget and attempt guards with an append-only JSONL ledger."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any


class GuardError(RuntimeError):
    """Raised when a run would violate its declared budget or attempt limit."""


class JsonlLedger:
    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.touch(exist_ok=True)

    def write(self, event: dict[str, Any]) -> None:
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
                )


class BudgetGuard:
    def __init__(
        self, max_usd: Decimal | None, ledger: JsonlLedger | None = None
    ) -> None:
        self.max_usd = max_usd
        self.ledger = ledger or JsonlLedger(None)
        self.spent = Decimal(0)

    def check(self, projected_usd: Decimal) -> None:
        if self.max_usd is not None and projected_usd > self.max_usd:
            self.ledger.write(
                {
                    "kind": "budget_exceeded",
                    "projected_usd": str(projected_usd),
                    "max_usd": str(self.max_usd),
                }
            )
            raise GuardError("declared USD budget exceeded")

    def record(self, cost_usd: Decimal) -> None:
        self.spent += cost_usd
        self.ledger.write(
            {"kind": "cost", "usd": str(cost_usd), "total_usd": str(self.spent)}
        )


class AttemptGuard:
    def __init__(
        self, max_attempts: int = 1, ledger: JsonlLedger | None = None
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts
        self.ledger = ledger or JsonlLedger(None)
        self.counts: dict[str, int] = {}

    def start(self, key: str) -> int:
        attempt = self.counts.get(key, 0) + 1
        if attempt > self.max_attempts:
            self.ledger.write(
                {"kind": "attempt_exceeded", "key": key, "attempt": attempt}
            )
            raise GuardError(f"attempt limit exceeded for {key}")
        self.counts[key] = attempt
        self.ledger.write({"kind": "attempt", "key": key, "attempt": attempt})
        return attempt

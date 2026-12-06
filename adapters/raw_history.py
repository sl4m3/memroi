"""Raw-history baseline adapter.

Keeps the raw ``content`` of every ingested event in chronological order and
returns the **entire** history accumulated so far. ``top_k`` is deliberately
ignored: the baseline is defined as putting the full raw history into context,
while ``top_k=8`` applies to memory adapters only. No headers are added, so
the tokens counted by the harness match the tokens actually supplied here.
It needs no keys, no service and no third-party dependency.
"""

from __future__ import annotations

from typing import Any


class RawHistoryAdapter:
    name = "raw_history"
    version = "0.1.0"

    def __init__(self) -> None:
        self.events: list[str] = []

    def reset(self) -> None:
        self.events = []

    def ingest(self, events: list[dict[str, Any]]) -> None:
        for event in events:
            self.events.append(str(event.get("content", "")))

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        # The baseline is the full history available at the probe, never a
        # sliding window. top_k belongs to memory adapters, not here.
        return list(self.events)

    def close(self) -> None:
        self.events = []

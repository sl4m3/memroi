"""Lower-bound control baseline adapter with no memory injection.

Ignores all ingested events and always returns an empty retrieval context so
runs can verify that benchmark probes are not solvable from model weights
alone (memory-required calibration).
"""

from __future__ import annotations

from typing import Any


class NoMemoryAdapter:
    name = "no_memory"
    version = "0.1.0"
    mode = "live"

    def reset(self) -> None:
        return None

    def ingest(self, events: list[dict[str, Any]]) -> None:
        return None

    def retrieve(self, query: str, top_k: int = 8) -> list[str]:
        return []

    def close(self) -> None:
        return None

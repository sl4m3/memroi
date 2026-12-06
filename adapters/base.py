"""Adapter contract shared by all memory backends.

Adapters only see chronological events and a retrieval query. They never see
rubric gold, probe answers or future evidence.
"""

from __future__ import annotations

from typing import Protocol


class Adapter(Protocol):
    name: str

    def reset(self) -> None: ...

    def ingest(self, events: list[dict]) -> None: ...

    def retrieve(self, query: str, top_k: int = 8) -> list[str]: ...

    def close(self) -> None: ...

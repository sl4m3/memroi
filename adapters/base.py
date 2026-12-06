"""Adapter contract shared by all memory backends.

Adapters only see chronological events and a retrieval query. They never see
rubric gold, probe answers or future evidence.

``Adapter`` is the unchanged v0.1 minimum: ``name``, ``reset()``,
``ingest(events)``, ``retrieve(query, top_k=8)`` and ``close()``. Everything
below that contract is optional and is read by the harness with ``getattr``,
so v0.1 adapters keep working untouched:

* ``version: str`` — pinned implementation version for the manifest;
* ``mode: "live" | "fallback" | "mock"`` — fallback/mock is never parity;
* ``healthcheck() -> bool`` — optional readiness probe, never used as accuracy;
* ``deviations: list[str]`` — declared departures from benchmark parity;
* ``limits: dict`` — declared service limits (top_k, embedding model/dims,
  async wait, service limits);
* ``docs_url`` / ``license`` — notices only, never secrets.

``MeteredAdapter`` is the optional metering extension. A metered adapter
returns token ``Usage`` (including failed but billed calls) and never USD:
the harness converts usage to USD with its own pinned price table. Adapters
without ``drain_usage()`` are honestly reported as ``unmetered``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:  # keeps the adapter core free of runtime harness imports
    from harness.cost import Usage


class Adapter(Protocol):
    name: str

    def reset(self) -> None: ...

    def ingest(self, events: list[dict]) -> None: ...

    def retrieve(self, query: str, top_k: int = 8) -> list[str]: ...

    def close(self) -> None: ...


class MeteredAdapter(Protocol):
    """Optional extension: report token usage since the previous drain."""

    def drain_usage(self) -> Usage | None: ...


#: Optional descriptors the runner reads via ``getattr`` (never required).
OPTIONAL_ADAPTER_ATTRIBUTES = (
    "version",
    "mode",
    "deviations",
    "limits",
    "docs_url",
    "license",
)

"""Provider boundary protocol.

A provider produces a closed-field answer from an agent view plus retrieved
context. It never receives probe gold by construction.
"""

from __future__ import annotations

from typing import Any, Protocol

from ..cost import Usage


class Provider(Protocol):
    name: str

    prompt_hash: str | None

    def answer(
        self,
        *,
        probe_id: str,
        goal: str,
        context: list[str],
        response_fields: list[str],
        agent_view: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    @property
    def usage(self) -> Usage: ...

    def close(self) -> None: ...

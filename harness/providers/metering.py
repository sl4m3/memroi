"""Single metering proxy at the provider boundary.

All agent calls are wrapped here; adapters cannot account for themselves.
Additional metered work (formation, retrieval) is recorded with ``record``.
"""

from __future__ import annotations

from typing import Any

from ..cost import Usage
from .base import Provider


class MeteringProxy:
    def __init__(self, provider: Provider) -> None:
        self.provider = provider
        self._usage = Usage()
        self.calls: int = 0
        self.stages: dict[str, Usage] = {}

    @property
    def name(self) -> str:
        return self.provider.name

    @property
    def prompt_hash(self) -> str | None:
        return getattr(self.provider, "prompt_hash", None)

    @property
    def usage(self) -> Usage:
        return self._usage

    def record(self, stage: str, usage: Usage) -> None:
        self._usage = self._usage.add(usage)
        self.stages[stage] = self.stages.get(stage, Usage()).add(usage)

    def answer(
        self,
        *,
        probe_id: str,
        goal: str,
        context: list[str],
        response_fields: list[str],
        agent_view: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        before = self.provider.usage
        answer = self.provider.answer(
            probe_id=probe_id,
            goal=goal,
            context=context,
            response_fields=response_fields,
            agent_view=agent_view,
        )
        after = self.provider.usage
        delta = Usage(
            input_tokens=after.input_tokens - before.input_tokens,
            cached_input_tokens=after.cached_input_tokens - before.cached_input_tokens,
            uncached_input_tokens=after.uncached_input_tokens
            - before.uncached_input_tokens,
            output_tokens=after.output_tokens - before.output_tokens,
            reasoning_tokens=after.reasoning_tokens - before.reasoning_tokens,
            successful_calls=after.successful_calls - before.successful_calls,
            failed_calls=after.failed_calls - before.failed_calls,
        )
        self.record("agent", delta)
        self.calls += 1
        return answer

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "calls": self.calls,
            "usage": self.usage.as_dict(),
            "by_stage": {
                stage: usage.as_dict() for stage, usage in self.stages.items()
            },
        }

    def close(self) -> None:
        self.provider.close()

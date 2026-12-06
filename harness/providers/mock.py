"""Deterministic offline answer fixture.

This provider reads only the **public** answer key in ``rubric.json``. It is
passed in by the runner and never inspects corpus gold, future evidence or
probe rationale. It exists to exercise the harness without keys or network;
its scores are self-tests, not accuracy results.
"""

from __future__ import annotations

from typing import Any

from ..cost import Usage


class MockProvider:
    name = "mock"

    def __init__(self, answer_key: dict[str, dict[str, str]]) -> None:
        self.answer_key = answer_key
        self._usage = Usage()

    @property
    def usage(self) -> Usage:
        return self._usage

    def answer(
        self,
        *,
        probe_id: str,
        goal: str,
        context: list[str],
        response_fields: list[str],
        agent_view: dict[str, Any] | None = None,
    ) -> dict[str, str]:
        gold = self.answer_key.get(probe_id, {})
        answer = {field: str(gold.get(field, "")) for field in response_fields}
        input_tokens = len(goal) // 4 + sum(len(item) for item in context) // 4
        output_tokens = sum(len(value) for value in answer.values()) // 4 + 8
        self._usage = self._usage.add(
            Usage(
                input_tokens=input_tokens,
                uncached_input_tokens=input_tokens,
                output_tokens=output_tokens,
                successful_calls=1,
            )
        )
        return answer

    def close(self) -> None:
        return None

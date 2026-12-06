"""Small stdlib helpers shared by the HTTP memory adapters.

Only explicitly reported token usage is accepted; nothing is estimated from
text length or response shape. No third-party dependencies.
"""

from __future__ import annotations

from typing import Any

from harness.cost import Usage

_USAGE_FIELDS = {
    "input_tokens": "input_tokens",
    "cached_input_tokens": "cached_input_tokens",
    "uncached_input_tokens": "uncached_input_tokens",
    "output_tokens": "output_tokens",
    "reasoning_tokens": "reasoning_tokens",
    "successful_calls": "successful_calls",
    "failed_calls": "failed_calls",
    "failed_billed_calls": "failed_calls",
}

_TEXT_KEYS = (
    "content",
    "memory",
    "text",
    "context",
    "answer",
    "fragment",
    "view",
)
_NESTED_KEYS = ("results", "data", "memories", "records", "items", "view")


def parse_explicit_usage(payload: Any) -> Usage | None:
    """Return usage only when a service response explicitly contains it."""
    if not isinstance(payload, dict):
        return None
    for source in (payload, payload.get("metadata")):
        if not isinstance(source, dict):
            continue
        raw = source.get("usage")
        if not isinstance(raw, dict):
            continue
        values: dict[str, int] = {}
        for key, field in _USAGE_FIELDS.items():
            value = raw.get(key)
            if isinstance(value, int) and not isinstance(value, bool):
                values[field] = value
        if values:
            return Usage(**values)
    return None


class UsageMeter:
    """Accumulate explicitly reported usage until the harness drains it."""

    def __init__(self) -> None:
        self._usage = Usage()
        self._reported = False

    def record(self, payload: Any) -> None:
        usage = parse_explicit_usage(payload)
        if usage is None:
            return
        self._usage = self._usage.add(usage)
        self._reported = True

    def drain(self) -> Usage | None:
        if not self._reported:
            return None
        usage, self._usage, self._reported = self._usage, Usage(), False
        return usage


def extract_texts(payload: Any, depth: int = 0) -> list[str]:
    """Pull text fragments out of known response shapes, without guessing."""
    if depth > 6:
        return []
    if isinstance(payload, str):
        return [payload] if payload else []
    if isinstance(payload, (list, tuple)):
        texts: list[str] = []
        for item in payload:
            texts.extend(extract_texts(item, depth + 1))
        return texts
    if isinstance(payload, dict):
        for key in _NESTED_KEYS:
            nested = payload.get(key)
            if isinstance(nested, (list, tuple, dict)):
                texts = extract_texts(nested, depth + 1)
                if texts:
                    return texts
        texts = []
        for key in _TEXT_KEYS:
            value = payload.get(key)
            if isinstance(value, str) and value:
                texts.append(value)
        return texts
    return []

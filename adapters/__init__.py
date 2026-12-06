"""Adapter registry. Imports are lazy so the core stays dependency-free."""

from __future__ import annotations

from typing import Any

from .base import Adapter
from .raw_history import RawHistoryAdapter


def get_adapter(name: str, config: Any) -> Adapter:
    if name == "raw_history":
        return RawHistoryAdapter()
    if name == "mem0":
        from .mem0 import Mem0Adapter

        return Mem0Adapter(
            base_url=config.mem0_base_url,
            api_key=config.mem0_api_key,
            mock=config.mem0_mock,
            timeout_s=config.timeout_s,
        )
    raise ValueError(f"unknown adapter: {name}")


__all__ = ["Adapter", "RawHistoryAdapter", "get_adapter"]

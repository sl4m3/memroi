"""Adapter registry. Imports are lazy so the core stays dependency-free."""

from __future__ import annotations

from typing import Any

from .base import Adapter
from .no_memory import NoMemoryAdapter
from .raw_history import RawHistoryAdapter


def get_adapter(name: str, config: Any) -> Adapter:
    if name == "raw_history":
        return RawHistoryAdapter()
    if name == "no_memory":
        return NoMemoryAdapter()
    if name == "mem0":
        from .mem0 import Mem0Adapter

        return Mem0Adapter(
            base_url=config.mem0_base_url,
            api_key=config.mem0_api_key,
            mock=config.mem0_mock,
            timeout_s=config.timeout_s,
        )
    if name == "reme":
        from .reme import ReMeAdapter

        return ReMeAdapter(timeout_s=config.timeout_s)
    if name == "cognee":
        from .cognee import CogneeAdapter

        return CogneeAdapter(timeout_s=config.timeout_s)
    if name == "hindsight":
        from .hindsight import HindsightAdapter

        return HindsightAdapter(timeout_s=config.timeout_s)
    if name == "zep":
        from .zep import ZepAdapter

        return ZepAdapter(timeout_s=config.timeout_s)
    if name == "supermemory_local":
        from .supermemory import SupermemoryAdapter

        return SupermemoryAdapter(timeout_s=config.timeout_s)
    if name == "claude_mem":
        from .claude_mem import ClaudeMemAdapter

        return ClaudeMemAdapter(timeout_s=config.timeout_s)
    if name == "ledgermind":
        from .ledgermind import LedgerMindAdapter

        return LedgerMindAdapter(timeout_s=config.timeout_s)
    raise ValueError(f"unknown adapter: {name}")


__all__ = ["Adapter", "NoMemoryAdapter", "RawHistoryAdapter", "get_adapter"]

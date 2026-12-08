"""Adapter registry and external plugin loader (zero mandatory deps)."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from pathlib import Path
from typing import Any

from .base import Adapter
from .no_memory import NoMemoryAdapter
from .raw_history import RawHistoryAdapter
from .sqlite_fts5 import SqliteFts5Adapter


def _instantiate_with_options(
    cls: Any, config: Any, options: dict[str, Any] | None
) -> Adapter:
    candidate: dict[str, Any] = {"timeout_s": getattr(config, "timeout_s", 30.0)}
    if options:
        candidate.update(options)
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        return cls()
    params = sig.parameters
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    if accepts_kwargs:
        return cls(**candidate)
    filtered = {k: v for k, v in candidate.items() if k in params}
    return cls(**filtered)


def _load_external_adapter(
    spec: str, config: Any, options: dict[str, Any] | None
) -> Adapter:
    module_part, _, attr_name = spec.rpartition(":")
    module_part = module_part.strip()
    attr_name = attr_name.strip()
    if not module_part or not attr_name:
        raise ValueError(
            f"external adapter spec {spec!r} must have 'module:Class' or 'path.py:Class' form"
        )
    path_candidate = Path(module_part)
    if module_part.endswith(".py") or path_candidate.is_file():
        resolved = path_candidate.resolve()
        if not resolved.is_file():
            raise ValueError(f"external adapter file not found: {resolved}")
        mod_name = f"memroi_external_adapter_{abs(hash(str(resolved)))}"
        loader_spec = importlib.util.spec_from_file_location(mod_name, str(resolved))
        if loader_spec is None or loader_spec.loader is None:
            raise ValueError(f"cannot load adapter module from {resolved}")
        module = importlib.util.module_from_spec(loader_spec)
        loader_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(module_part)
    cls = getattr(module, attr_name, None)
    if cls is None:
        raise ValueError(
            f"adapter attribute {attr_name!r} not found in {module_part!r}"
        )
    return _instantiate_with_options(cls, config, options)


def get_adapter(
    name: str, config: Any, *, options: dict[str, Any] | None = None
) -> Adapter:
    if name == "raw_history":
        return RawHistoryAdapter()
    if name == "no_memory":
        return NoMemoryAdapter()
    if name == "sqlite_fts5":
        return SqliteFts5Adapter()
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
    if name == "http_generic":
        from .http_generic import HttpGenericAdapter

        return _instantiate_with_options(HttpGenericAdapter, config, options)
    if ":" in name:
        return _load_external_adapter(name, config, options)
    raise ValueError(f"unknown adapter: {name}")


__all__ = [
    "Adapter",
    "NoMemoryAdapter",
    "RawHistoryAdapter",
    "SqliteFts5Adapter",
    "get_adapter",
]

"""Environment-only configuration for MemROI.

Every setting has a safe offline default. Credentials are read from the
environment at runtime and are never stored in this file or in reports.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


VALID_ADAPTER_MODES = ("live", "fallback", "mock")


def adapter_mode(name: str) -> str:
    """Resolve an adapter's generic run mode from the environment.

    Precedence: ``MEMROI_<ADAPTER>_MODE`` > ``MEMROI_ADAPTER_MODE`` >
    ``MEMROI_<ADAPTER>_MOCK=1`` (⇒ ``mock``) > ``live``. No adapter-specific
    ``Config`` fields are introduced; existing ``MEMROI_*`` names are intact.
    """
    upper = name.upper()
    raw = os.environ.get(f"MEMROI_{upper}_MODE") or os.environ.get(
        "MEMROI_ADAPTER_MODE"
    )
    if raw:
        mode = raw.strip().lower()
    elif _env_bool(f"MEMROI_{upper}_MOCK", False):
        mode = "mock"
    else:
        mode = "live"
    if mode not in VALID_ADAPTER_MODES:
        raise ValueError(
            f"adapter mode must be one of {', '.join(VALID_ADAPTER_MODES)}"
        )
    return mode


@dataclass(frozen=True)
class Config:
    """Runtime settings shared by adapters, guards, metering and the runner."""

    top_k: int = 8
    max_attempts: int = 1
    timeout_s: float = 30.0
    budget_usd: Decimal | None = None
    provider: str = "mock"
    mem0_base_url: str = "http://127.0.0.1:8888"
    mem0_api_key: str | None = None
    mem0_mock: bool = False
    agent_base_url: str | None = None
    agent_model: str | None = None
    agent_api_key: str | None = None
    reasoning_effort: str | None = None
    ledger_path: str | None = None

    @classmethod
    def from_env(cls) -> "Config":
        budget_raw = os.environ.get("MEMROI_BUDGET_USD")
        budget = None
        if budget_raw:
            try:
                budget = Decimal(budget_raw)
            except InvalidOperation as exc:
                raise ValueError("MEMROI_BUDGET_USD must be a decimal number") from exc
        return cls(
            top_k=_env_int("MEMROI_TOP_K", 8),
            max_attempts=_env_int("MEMROI_MAX_ATTEMPTS", 1),
            timeout_s=_env_float("MEMROI_TIMEOUT_S", 30.0),
            budget_usd=budget,
            provider=os.environ.get("MEMROI_PROVIDER", "mock"),
            mem0_base_url=os.environ.get(
                "MEMROI_MEM0_BASE_URL", "http://127.0.0.1:8888"
            ),
            mem0_api_key=os.environ.get("MEMROI_MEM0_API_KEY") or None,
            mem0_mock=_env_bool("MEMROI_MEM0_MOCK", False),
            agent_base_url=os.environ.get("MEMROI_AGENT_BASE_URL") or None,
            agent_model=os.environ.get("MEMROI_AGENT_MODEL") or None,
            agent_api_key=os.environ.get("MEMROI_AGENT_API_KEY") or None,
            reasoning_effort=os.environ.get("MEMROI_REASONING_EFFORT") or None,
            ledger_path=os.environ.get("MEMROI_LEDGER_PATH") or None,
        )

    def parity(self) -> dict[str, object]:
        """Public parity settings recorded in every run manifest."""
        data: dict[str, object] = {
            "top_k": self.top_k,
            "max_attempts": self.max_attempts,
            "timeout_s": self.timeout_s,
            "budget_usd": str(self.budget_usd) if self.budget_usd is not None else None,
            "provider": self.provider,
            "agent_model": self.agent_model,
            "metering_point": "provider_boundary",
        }
        if self.reasoning_effort is not None:
            data["reasoning_effort"] = self.reasoning_effort
        return data

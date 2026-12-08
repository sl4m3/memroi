"""Declarative experiment specification for the MemROI scientific station.

Validates model profiles (requiring explicit ``reasoning_effort`` for any
non-mock LLM), embedding configuration, three-layer pricing tables, execution
policy, and target memory arms before a single paid call is made.
Standard library only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping

from .cost import PRICE_DATE, PRICING_SOURCE, PriceTable, Usage
from .schema import digest

ROOT = Path(__file__).resolve().parents[1]

VALID_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high"})
VALID_AGENT_MODES = frozenset({"action_loop", "cli_simulator", "single_shot"})
VALID_INGEST_GRANULARITIES = frozenset({"round", "event"})
VALID_STRUCTURED_MODES = frozenset({"auto", "json_object", "prompt_only"})
VALID_SCORING_MODES = frozenset({"semantic", "exact"})

SUITE_PATHS: dict[str, tuple[Path, Path]] = {
    "mini": (
        ROOT / "examples/mini-15-rounds/corpus.json",
        ROOT / "examples/mini-15-rounds/rubric.json",
    ),
    "real": (
        ROOT / "data/memory-lifecycle-2026-11-22/corpus.json",
        ROOT / "data/memory-lifecycle-2026-11-22/rubric.json",
    ),
}


def _dec(value: Any, default: str = "0") -> Decimal:
    raw = default if value is None else str(value).strip()
    try:
        parsed = Decimal(raw)
    except InvalidOperation as exc:
        raise ValueError(f"invalid decimal rate: {value!r}") from exc
    if not parsed.is_finite() or parsed < 0:
        raise ValueError(f"rate must be non-negative: {value!r}")
    return parsed


@dataclass(frozen=True)
class PricingSpec:
    """Dated per-million token rates for one model or reference baseline."""

    input_per_m: Decimal = Decimal("2.50")
    cached_input_per_m: Decimal = Decimal("0.25")
    output_per_m: Decimal = Decimal("10.00")
    reasoning_per_m: Decimal = Decimal("10.00")
    embedding_per_m: Decimal = Decimal("0.00")
    pricing_source: str = PRICING_SOURCE
    as_of: str = PRICE_DATE

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "PricingSpec":
        if not raw:
            return cls()
        return cls(
            input_per_m=_dec(raw.get("input_per_m"), "2.50"),
            cached_input_per_m=_dec(raw.get("cached_input_per_m"), "0.25"),
            output_per_m=_dec(raw.get("output_per_m"), "10.00"),
            reasoning_per_m=_dec(raw.get("reasoning_per_m"), "10.00"),
            embedding_per_m=_dec(raw.get("embedding_per_m"), "0.00"),
            pricing_source=str(raw.get("pricing_source") or PRICING_SOURCE),
            as_of=str(raw.get("as_of") or PRICE_DATE),
        )

    def to_price_table(self) -> PriceTable:
        return PriceTable(
            as_of=self.as_of,
            pricing_source=self.pricing_source,
            input=self.input_per_m,
            cached_input=self.cached_input_per_m,
            output=self.output_per_m,
            reasoning=self.reasoning_per_m,
        )

    def cost_usd(self, usage: Usage, *, is_embedding: bool = False) -> Decimal:
        if is_embedding:
            return (Decimal(usage.input_tokens) * self.embedding_per_m) / Decimal(
                1_000_000
            )
        uncached = usage.uncached_input_tokens or max(
            0, usage.input_tokens - usage.cached_input_tokens
        )
        return (
            Decimal(uncached) * self.input_per_m
            + Decimal(usage.cached_input_tokens) * self.cached_input_per_m
            + Decimal(usage.output_tokens) * self.output_per_m
            + Decimal(usage.reasoning_tokens) * self.reasoning_per_m
        ) / Decimal(1_000_000)

    def to_dict(self) -> dict[str, str]:
        return {
            "as_of": self.as_of,
            "pricing_source": self.pricing_source,
            "input_per_m": str(self.input_per_m),
            "cached_input_per_m": str(self.cached_input_per_m),
            "output_per_m": str(self.output_per_m),
            "reasoning_per_m": str(self.reasoning_per_m),
            "embedding_per_m": str(self.embedding_per_m),
        }


@dataclass(frozen=True)
class ModelProfile:
    """Explicit LLM endpoint, routing, reasoning, and pricing settings."""

    provider: str = "mock"
    base_url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    route: str | None = None
    allow_fallbacks: bool = False
    reasoning_effort: str | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    structured_output_mode: str = "auto"
    timeout_s: float = 120.0
    service_tier: str | None = None
    pricing: PricingSpec = field(default_factory=PricingSpec)

    def __post_init__(self) -> None:
        if self.structured_output_mode not in VALID_STRUCTURED_MODES:
            raise ValueError(
                f"structured_output_mode must be one of {sorted(VALID_STRUCTURED_MODES)}"
            )
        if self.provider != "mock":
            if self.reasoning_effort not in VALID_REASONING_EFFORTS:
                raise ValueError(
                    "non-mock ModelProfile requires explicit reasoning_effort in "
                    f"{sorted(VALID_REASONING_EFFORTS)}"
                )
            if not self.base_url or not self.model:
                raise ValueError("non-mock ModelProfile requires base_url and model")
        elif (
            self.reasoning_effort is not None
            and self.reasoning_effort not in VALID_REASONING_EFFORTS
        ):
            raise ValueError(
                f"invalid reasoning_effort: {self.reasoning_effort!r}"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "ModelProfile":
        if not raw:
            return cls()
        return cls(
            provider=str(raw.get("provider", "mock")),
            base_url=str(raw["base_url"]).rstrip("/") if raw.get("base_url") else None,
            model=str(raw["model"]) if raw.get("model") else None,
            api_key_env=str(raw["api_key_env"]) if raw.get("api_key_env") else None,
            route=str(raw["route"]) if raw.get("route") else None,
            allow_fallbacks=bool(raw.get("allow_fallbacks", False)),
            reasoning_effort=(
                str(raw["reasoning_effort"]).strip().lower()
                if raw.get("reasoning_effort") is not None
                else None
            ),
            temperature=float(raw.get("temperature", 0.0)),
            max_tokens=int(raw["max_tokens"]) if raw.get("max_tokens") is not None else None,
            structured_output_mode=str(raw.get("structured_output_mode", "auto")),
            timeout_s=float(raw.get("timeout_s", 120.0)),
            service_tier=(
                str(raw["service_tier"]).strip() if raw.get("service_tier") else None
            ),
            pricing=PricingSpec.from_dict(raw.get("pricing")),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "route": self.route,
            "allow_fallbacks": self.allow_fallbacks,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "structured_output_mode": self.structured_output_mode,
            "timeout_s": self.timeout_s,
            "pricing": self.pricing.to_dict(),
        }
        if self.service_tier is not None:
            out["service_tier"] = self.service_tier
        return out


@dataclass(frozen=True)
class EmbeddingProfile:
    """Explicit embedding service/model configuration and pricing."""

    provider: str = "builtin_local"
    base_url: str | None = None
    model: str | None = None
    api_key_env: str | None = None
    dimensions: int | None = None
    model_aliases: tuple[str, ...] = ()
    pricing: PricingSpec = field(default_factory=PricingSpec)
    builtin_local: bool = True

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "EmbeddingProfile":
        if not raw:
            return cls()
        return cls(
            provider=str(raw.get("provider", "builtin_local")),
            base_url=str(raw["base_url"]).rstrip("/") if raw.get("base_url") else None,
            model=str(raw["model"]) if raw.get("model") else None,
            api_key_env=str(raw["api_key_env"]) if raw.get("api_key_env") else None,
            dimensions=int(raw["dimensions"]) if raw.get("dimensions") is not None else None,
            model_aliases=tuple(str(x) for x in raw.get("model_aliases", ())),
            pricing=PricingSpec.from_dict(raw.get("pricing")),
            builtin_local=bool(raw.get("builtin_local", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "dimensions": self.dimensions,
            "model_aliases": list(self.model_aliases),
            "pricing": self.pricing.to_dict(),
            "builtin_local": self.builtin_local,
        }


@dataclass(frozen=True)
class ExecutionPolicy:
    """Protocol execution parameters shared across every arm."""

    agent_mode: str = "action_loop"
    ingest_granularity: str = "round"
    top_k: int = 8
    injection_token_cap: int = 4096
    max_attempts: int = 1
    max_action_steps: int = 16
    max_protocol_repairs: int = 2
    budget_cap_usd: Decimal | None = None
    repeats: int = 1
    scoring_mode: str = "semantic"
    scenario_concurrency: int = 1

    def __post_init__(self) -> None:
        if self.agent_mode not in VALID_AGENT_MODES:
            raise ValueError(f"agent_mode must be one of {sorted(VALID_AGENT_MODES)}")
        if self.ingest_granularity not in VALID_INGEST_GRANULARITIES:
            raise ValueError(
                f"ingest_granularity must be one of {sorted(VALID_INGEST_GRANULARITIES)}"
            )
        if self.top_k < 0:
            raise ValueError("top_k must be >= 0")
        if self.injection_token_cap <= 0:
            raise ValueError("injection_token_cap must be > 0")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.max_action_steps < 1:
            raise ValueError("max_action_steps must be >= 1")
        if self.max_protocol_repairs < 0:
            raise ValueError("max_protocol_repairs must be >= 0")
        if self.budget_cap_usd is not None and self.budget_cap_usd <= 0:
            raise ValueError("budget_cap_usd must be positive")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        if self.scoring_mode not in VALID_SCORING_MODES:
            raise ValueError(
                f"scoring_mode must be one of {sorted(VALID_SCORING_MODES)}"
            )
        if self.scenario_concurrency < 1:
            raise ValueError("scenario_concurrency must be >= 1")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "ExecutionPolicy":
        if not raw:
            return cls()
        cap_raw = raw.get("budget_cap_usd")
        cap = _dec(cap_raw) if cap_raw is not None else None
        return cls(
            agent_mode=str(raw.get("agent_mode", "action_loop")),
            ingest_granularity=str(raw.get("ingest_granularity", "round")),
            top_k=int(raw.get("top_k", 8)),
            injection_token_cap=int(raw.get("injection_token_cap", 4096)),
            max_attempts=int(raw.get("max_attempts", 1)),
            max_action_steps=int(raw.get("max_action_steps", 16)),
            max_protocol_repairs=int(raw.get("max_protocol_repairs", 2)),
            budget_cap_usd=cap,
            repeats=int(raw.get("repeats", 1)),
            scoring_mode=str(raw.get("scoring_mode", "semantic")),
            scenario_concurrency=int(raw.get("scenario_concurrency", 1)),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "agent_mode": self.agent_mode,
            "ingest_granularity": self.ingest_granularity,
            "top_k": self.top_k,
            "injection_token_cap": self.injection_token_cap,
            "max_attempts": self.max_attempts,
            "max_action_steps": self.max_action_steps,
            "max_protocol_repairs": self.max_protocol_repairs,
            "budget_cap_usd": (
                str(self.budget_cap_usd) if self.budget_cap_usd is not None else None
            ),
        }
        if self.repeats != 1:
            out["repeats"] = self.repeats
        if self.scoring_mode != "semantic":
            out["scoring_mode"] = self.scoring_mode
        if self.scenario_concurrency != 1:
            out["scenario_concurrency"] = self.scenario_concurrency
        return out


@dataclass(frozen=True)
class ArmSpec:
    """Single memory system arm in an experiment matrix."""

    adapter: str
    version: str | None = None
    mode: str | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    use_proxy: bool = False
    proxy_port: int = 0
    notes: str = ""
    adapter_options: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArmSpec":
        adapter = str(raw.get("adapter", "")).strip()
        if not adapter:
            raise ValueError("arm adapter name is required")
        opts_raw = raw.get("adapter_options")
        if opts_raw is not None and not isinstance(opts_raw, Mapping):
            raise ValueError("arm adapter_options must be a JSON object")
        return cls(
            adapter=adapter,
            version=str(raw["version"]) if raw.get("version") else None,
            mode=str(raw["mode"]) if raw.get("mode") else None,
            base_url=str(raw["base_url"]).rstrip("/") if raw.get("base_url") else None,
            api_key_env=str(raw["api_key_env"]) if raw.get("api_key_env") else None,
            use_proxy=bool(raw.get("use_proxy", False)),
            proxy_port=int(raw.get("proxy_port", 0)),
            notes=str(raw.get("notes", "")),
            adapter_options=dict(opts_raw) if opts_raw else {},
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "adapter": self.adapter,
            "version": self.version,
            "mode": self.mode,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "use_proxy": self.use_proxy,
            "proxy_port": self.proxy_port,
            "notes": self.notes,
        }
        if self.adapter_options:
            out["adapter_options"] = dict(self.adapter_options)
        return out


@dataclass(frozen=True)
class ExperimentSpec:
    """Complete, self-describing experiment passport."""

    name: str
    suite: str
    corpus_path: Path
    rubric_path: Path
    scenario_filter: tuple[str, ...] = ()
    probe_filter: tuple[str, ...] = ()
    agent_llm: ModelProfile = field(default_factory=ModelProfile)
    memory_llm: ModelProfile = field(default_factory=ModelProfile)
    embedding: EmbeddingProfile = field(default_factory=EmbeddingProfile)
    execution: ExecutionPolicy = field(default_factory=ExecutionPolicy)
    arms: tuple[ArmSpec, ...] = ()
    reference_pricing: PricingSpec = field(default_factory=PricingSpec)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("experiment name is required")
        if not self.arms:
            raise ValueError("experiment requires at least one arm")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "suite": self.suite,
            "corpus_path": str(self.corpus_path),
            "rubric_path": str(self.rubric_path),
            "scenario_filter": list(self.scenario_filter),
            "probe_filter": list(self.probe_filter),
            "agent_llm": self.agent_llm.to_dict(),
            "memory_llm": self.memory_llm.to_dict(),
            "embedding": self.embedding.to_dict(),
            "execution": self.execution.to_dict(),
            "arms": [arm.to_dict() for arm in self.arms],
            "reference_pricing": self.reference_pricing.to_dict(),
        }

    def sha256(self) -> str:
        return digest(self.to_dict())


def _resolve_path(raw_path: str, base_dir: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    rel_to_spec = (base_dir / candidate).resolve()
    if rel_to_spec.exists():
        return rel_to_spec
    return (ROOT / candidate).resolve()


def experiment_spec_from_dict(
    raw: Mapping[str, Any], *, base_dir: Path | None = None
) -> ExperimentSpec:
    """Parse and validate an ``ExperimentSpec`` from a raw JSON mapping."""
    if not isinstance(raw, Mapping):
        raise ValueError("experiment spec must be a JSON object")

    anchor = base_dir if base_dir is not None else ROOT
    suite = str(raw.get("suite", "mini"))
    if raw.get("corpus_path") and raw.get("rubric_path"):
        corpus_path = _resolve_path(str(raw["corpus_path"]), anchor)
        rubric_path = _resolve_path(str(raw["rubric_path"]), anchor)
    elif suite in SUITE_PATHS:
        corpus_path, rubric_path = SUITE_PATHS[suite]
    else:
        raise ValueError(
            f"unknown suite {suite!r}; supply corpus_path and rubric_path"
        )

    arms = tuple(ArmSpec.from_dict(item) for item in raw.get("arms", []))
    return ExperimentSpec(
        name=str(raw.get("name") or "experiment"),
        suite=suite,
        corpus_path=corpus_path,
        rubric_path=rubric_path,
        scenario_filter=tuple(str(x) for x in raw.get("scenario_filter", ())),
        probe_filter=tuple(str(x) for x in raw.get("probe_filter", ())),
        agent_llm=ModelProfile.from_dict(raw.get("agent_llm")),
        memory_llm=ModelProfile.from_dict(raw.get("memory_llm")),
        embedding=EmbeddingProfile.from_dict(raw.get("embedding")),
        execution=ExecutionPolicy.from_dict(raw.get("execution")),
        arms=arms,
        reference_pricing=PricingSpec.from_dict(raw.get("reference_pricing")),
    )


def load_experiment_spec(path: Path) -> ExperimentSpec:
    """Load and validate an ``ExperimentSpec`` JSON file."""
    resolved = path.resolve()
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment spec must be a JSON object")
    spec = experiment_spec_from_dict(raw, base_dir=resolved.parent)
    if not raw.get("name"):
        return ExperimentSpec(
            name=resolved.stem,
            suite=spec.suite,
            corpus_path=spec.corpus_path,
            rubric_path=spec.rubric_path,
            scenario_filter=spec.scenario_filter,
            probe_filter=spec.probe_filter,
            agent_llm=spec.agent_llm,
            memory_llm=spec.memory_llm,
            embedding=spec.embedding,
            execution=spec.execution,
            arms=spec.arms,
            reference_pricing=spec.reference_pricing,
        )
    return spec

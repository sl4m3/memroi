#!/usr/bin/env python3
"""Unified config-driven runner for the memory-lifecycle benchmark.

Usage: copy ``presets/all.json`` (or ``calibration.json`` / a file from
``presets/scenarios/``), adjust paths if needed, then run
``python tools/run_memory_lifecycle.py --config <file>``. The JSON file is the
only launch input. One experiment runs the configured memory baselines under
the same ``cli_simulator`` agent.

Importing this module starts nothing; a live (paid) run happens only in
:func:`main`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.bundle_verify import verify_bundle  # noqa: E402
from harness.spec import (  # noqa: E402
    ArmSpec,
    EmbeddingProfile,
    ExecutionPolicy,
    ExperimentSpec,
    ModelProfile,
    PricingSpec,
)
from harness.station import run_experiment  # noqa: E402

BASELINE_ARMS: tuple[str, ...] = ("no_memory", "sqlite_fts5", "raw_history")
ALLOWED_ARMS: tuple[str, ...] = BASELINE_ARMS
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
BASELINE_EMBEDDING_MODEL = "openai/text-embedding-3-small"
BASELINE_EMBEDDING_DIMENSIONS = 1536
REPEATS_ERROR = "--repeats > 1 is not supported: arms share one run config"

COMMON_CONFIG_KEYS: tuple[str, ...] = (
    "schema_version",
    "out_dir",
    "name",
    "resume",
    "corpus",
    "rubric",
    "scenarios",
    "concurrency",
    "repeats",
    "budget_cap_usd",
    "model",
    "route",
    "agent_max_tokens",
    "memory_max_tokens",
    "max_actions",
    "generation_concurrency",
    "arms",
    "openrouter_token_file",
)
# Optional live-parity keys shared with the action-task runner. They are not
# required by legacy configs; old presets keep the built-in defaults.
LIVE_PARITY_CONFIG_KEYS: tuple[str, ...] = (
    "sessions",
    "base_url",
    "agent_reasoning_effort",
    "memory_reasoning_effort",
    "temperature",
    "timeout_s",
    "top_k",
    "injection_budget_tokens",
    "context_budget_tokens",
    "input_rate_usd_per_million",
    "output_rate_usd_per_million",
)
ALL_CONFIG_KEYS: tuple[str, ...] = (*COMMON_CONFIG_KEYS, *LIVE_PARITY_CONFIG_KEYS)
_NUMERIC_CONFIG_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "resume",
        "scenarios",
        "concurrency",
        "repeats",
        "budget_cap_usd",
        "agent_max_tokens",
        "memory_max_tokens",
        "max_actions",
        "generation_concurrency",
        "arms",
        "temperature",
        "timeout_s",
        "top_k",
        "injection_budget_tokens",
        "context_budget_tokens",
        "input_rate_usd_per_million",
        "output_rate_usd_per_million",
    }
)
_STRING_KEYS: tuple[str, ...] = tuple(
    key for key in ALL_CONFIG_KEYS if key not in _NUMERIC_CONFIG_KEYS
)


class OutDirNotEmptyError(FileExistsError, ValueError):
    """Raised when a non-empty output directory needs ``resume: true``."""


def _reject_inline_secrets(node: Any, location: str) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            name = str(key)
            lower = name.lower()
            if (
                lower in {"api_key", "openrouter_token", "inference_token"}
                or lower.endswith("_api_key")
                or (lower.endswith("_token") and not lower.endswith("_token_file"))
            ):
                raise ValueError(
                    f"inline secrets are not allowed at {location}.{name}: "
                    "use *_token_file"
                )
            _reject_inline_secrets(value, f"{location}.{name}")
    elif isinstance(node, (list, tuple)):
        for index, value in enumerate(node):
            _reject_inline_secrets(value, f"{location}[{index}]")


def validate_repeats(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != 1:
        raise ValueError(REPEATS_ERROR)
    return 1


def load_run_config(path: str | Path) -> dict[str, Any]:
    """Read and validate the one JSON file that defines the whole run."""
    raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("run config must be a JSON object")
    _reject_inline_secrets(raw, "$")

    missing = [key for key in COMMON_CONFIG_KEYS if key not in raw]
    if missing:
        raise ValueError("missing run config keys: " + ", ".join(missing))
    unknown = [str(key) for key in raw if key not in ALL_CONFIG_KEYS]
    if unknown:
        raise ValueError("unknown run config keys: " + ", ".join(sorted(unknown)))

    arms_raw = raw["arms"]
    if not isinstance(arms_raw, list) or not arms_raw:
        raise ValueError("arms must be a non-empty list")
    if any(not isinstance(arm, str) or not arm.strip() for arm in arms_raw):
        raise ValueError("arms must be non-empty strings")
    arms = [arm.strip() for arm in arms_raw]
    unknown_arms = [arm for arm in arms if arm not in ALLOWED_ARMS]
    if unknown_arms:
        raise ValueError("unknown arm(s): " + ", ".join(unknown_arms))
    if len(set(arms)) != len(arms):
        raise ValueError("arms must not contain duplicates")

    cfg = dict(raw)
    version = cfg["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int) or version != 1:
        raise ValueError("schema_version must be 1")
    for key in _STRING_KEYS:
        if key not in cfg:
            continue
        value = cfg[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
        cfg[key] = value.strip()
    if Path(cfg["name"]).name != cfg["name"] or cfg["name"] in {".", ".."}:
        raise ValueError("name must be a plain directory name")
    if not isinstance(cfg["resume"], bool):
        raise ValueError("resume must be a boolean")

    scenarios = cfg["scenarios"]
    if not isinstance(scenarios, list) or any(
        not isinstance(item, str) or not item.strip() for item in scenarios
    ):
        raise ValueError("scenarios must be a list of non-empty strings")
    cfg["scenarios"] = [item.strip() for item in scenarios]

    for key in (
        "concurrency",
        "agent_max_tokens",
        "memory_max_tokens",
        "max_actions",
        "generation_concurrency",
    ):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in (
        "timeout_s",
        "top_k",
        "injection_budget_tokens",
        "context_budget_tokens",
    ):
        if key not in cfg:
            continue
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in (
        "temperature",
        "input_rate_usd_per_million",
        "output_rate_usd_per_million",
    ):
        if key not in cfg:
            continue
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"{key} must be a non-negative number")
    cfg["repeats"] = validate_repeats(cfg["repeats"])

    try:
        cap = Decimal(str(cfg["budget_cap_usd"]))
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"invalid budget_cap_usd: {exc}") from exc
    if not cap.is_finite() or cap <= 0:
        raise ValueError("budget_cap_usd must be positive and finite")
    cfg["budget_cap_usd"] = cap
    cfg["arms"] = arms
    return cfg


def resolve_config_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def select_scenarios(
    available: Sequence[str], requested: Sequence[str] | None
) -> list[str]:
    ids = [str(item).strip() for item in available if str(item).strip()]
    if not requested:
        return list(ids)
    wanted = {str(item).strip() for item in requested if str(item).strip()}
    unknown = sorted(wanted.difference(ids))
    if unknown:
        raise ValueError("unknown scenario(s): " + ", ".join(unknown))
    return [scenario for scenario in ids if scenario in wanted]


def ensure_fresh_out_dir(out_dir: str | Path, *, resume: bool = False) -> Path:
    path = Path(out_dir).expanduser().resolve()
    if path.exists():
        if not path.is_dir():
            raise NotADirectoryError(f"out_dir is not a directory: {path}")
        if not resume and any(path.iterdir()):
            raise OutDirNotEmptyError(
                f"out_dir {path} is not empty; set resume=true in the run config "
                "to continue it"
            )
    else:
        path.mkdir(parents=True, exist_ok=True)
    return path


def read_token_file(token_file: str | Path, *, key: str) -> str:
    path = Path(token_file).expanduser()
    if not path.is_file():
        raise ValueError(f"{key} token file does not exist: {path}")
    token = path.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"{key} token file is empty: {path}")
    return token


def _json_value(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


def config_for_save(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {key: _json_value(cfg.get(key)) for key in ALL_CONFIG_KEYS}


def config_sha256(cfg: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config_for_save(cfg), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def diff_run_configs(current: Mapping[str, Any], saved: Mapping[str, Any]) -> list[str]:
    left, right = config_for_save(current), config_for_save(saved)
    return [
        key for key in ALL_CONFIG_KEYS if key != "resume" and left[key] != right[key]
    ]


def save_or_verify_run_config(
    out_dir: str | Path, name: str, cfg: Mapping[str, Any], *, resume: bool
) -> str:
    arm_dir = Path(out_dir).expanduser().resolve() / name
    arm_dir.mkdir(parents=True, exist_ok=True)
    path = arm_dir / "run_config.json"
    if path.is_file():
        if not resume:
            raise OutDirNotEmptyError(
                f"run_config.json already exists at {path}; set resume=true in the config"
            )
        changed = diff_run_configs(cfg, load_run_config(path))
        if changed:
            raise ValueError(
                "run config differs from saved run_config.json (ignoring resume): "
                + ", ".join(changed)
            )
    else:
        path.write_text(
            json.dumps(
                config_for_save(cfg), sort_keys=True, ensure_ascii=False, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
    return config_sha256(cfg)


def _model_pricing() -> PricingSpec:
    return PricingSpec(
        as_of="2026-12-06",
        pricing_source="openrouter-model-card",
        input_per_m=Decimal("0.10"),
        cached_input_per_m=Decimal("0.004"),
        output_per_m=Decimal("0.50"),
        reasoning_per_m=Decimal("0.50"),
        embedding_per_m=Decimal("0.00"),
    )


def build_execution_policy(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "agent_mode": "cli_simulator",
        "ingest_granularity": "round",
        "top_k": 8,
        "injection_token_cap": 4096,
        "max_attempts": 1,
        "max_action_steps": int(cfg["max_actions"]),
        "max_protocol_repairs": 2,
        "repeats": 1,
        "scoring_mode": "semantic",
        "scenario_concurrency": int(cfg["concurrency"]),
        "budget_cap_usd": cfg["budget_cap_usd"],
    }


def build_llm_profiles(cfg: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    pricing = _model_pricing()
    common = {
        "provider": "openai_compatible",
        "base_url": OPENROUTER_BASE_URL,
        "model": cfg["model"],
        "api_key_env": "OPENROUTER_API_KEY",
        "route": cfg["route"],
        "allow_fallbacks": False,
        "temperature": 0.0,
        "timeout_s": 120.0,
        "pricing": pricing,
    }
    embedding = {
        "provider": "openai_compatible",
        "base_url": OPENROUTER_BASE_URL,
        "model": BASELINE_EMBEDDING_MODEL,
        "api_key_env": "OPENROUTER_API_KEY",
        "dimensions": BASELINE_EMBEDDING_DIMENSIONS,
        "builtin_local": False,
        "pricing": pricing,
    }
    return {
        "agent_llm": {
            **common,
            "reasoning_effort": str(cfg.get("agent_reasoning_effort") or "low"),
            "max_tokens": int(cfg["agent_max_tokens"]),
        },
        "memory_llm": {
            **common,
            "reasoning_effort": str(cfg.get("memory_reasoning_effort") or "minimal"),
            "max_tokens": int(cfg["memory_max_tokens"]),
        },
        "embedding": embedding,
    }


def build_arm_specs(cfg: Mapping[str, Any]) -> tuple[ArmSpec, ...]:
    return tuple(
        ArmSpec(
            adapter=arm,
            mode="live",
            use_proxy=False,
            notes=f"Local {arm} baseline arm (no LedgerMind service)",
        )
        for arm in cfg["arms"]
    )


def build_experiment_spec(
    cfg: Mapping[str, Any],
    *,
    corpus_path: str | Path,
    rubric_path: str | Path,
    scenarios: Sequence[str],
) -> ExperimentSpec:
    profiles = build_llm_profiles(cfg)
    return ExperimentSpec(
        name=cfg["name"],
        suite="memory-lifecycle",
        corpus_path=Path(corpus_path),
        rubric_path=Path(rubric_path),
        scenario_filter=tuple(scenarios),
        agent_llm=ModelProfile(**profiles["agent_llm"]),
        memory_llm=ModelProfile(**profiles["memory_llm"]),
        embedding=EmbeddingProfile(**profiles["embedding"]),
        execution=ExecutionPolicy(**build_execution_policy(cfg)),
        arms=build_arm_specs(cfg),
        reference_pricing=_model_pricing(),
    )


def _as_number(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{float(value):.6f}"
    return "-" if value is None else str(value)


def format_comparison_table(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [f"{'arm':20} {'passed/total':14} {'actual_usd':>12} {'key_delta_usd':>14}"]
    for row in rows:
        lines.append(
            f"{str(row['arm']):20} {str(row['passed/total']):14} "
            f"{str(row['actual_usd']):>12} {str(row['key_delta_usd']):>14}"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", required=True, help="path to the JSON run config (only input)"
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        cfg = load_run_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))

    out_dir = resolve_config_path(cfg["out_dir"])
    ensure_fresh_out_dir(out_dir, resume=cfg["resume"])
    print(
        "config_sha256:",
        save_or_verify_run_config(out_dir, cfg["name"], cfg, resume=cfg["resume"]),
    )

    corpus_path = resolve_config_path(cfg["corpus"])
    rubric_path = resolve_config_path(cfg["rubric"])
    for path in (corpus_path, rubric_path):
        if not path.is_file():
            parser.error(f"missing corpus/rubric file: {path}")
    if "openrouter_token_file" not in cfg:
        parser.error("openrouter_token_file is required for the agent")
    try:
        openrouter_token = read_token_file(
            resolve_config_path(cfg["openrouter_token_file"]),
            key="openrouter_token_file",
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    os.environ["OPENROUTER_API_KEY"] = openrouter_token

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    scenarios = select_scenarios(
        [str(case["id"]) for case in corpus["scenarios"]], cfg["scenarios"]
    )
    spec = build_experiment_spec(
        cfg,
        corpus_path=corpus_path,
        rubric_path=rubric_path,
        scenarios=scenarios,
    )
    run_experiment(spec, out_dir, resume=cfg["resume"])

    rows: list[dict[str, Any]] = []
    all_valid = True
    for arm in cfg["arms"]:
        bundle_dir = out_dir / cfg["name"] / arm
        ver = verify_bundle(bundle_dir)
        metrics: dict[str, Any] = {}
        billing: dict[str, Any] = {}
        metrics_file = bundle_dir / "metrics.json"
        billing_file = bundle_dir / "billing.json"
        if metrics_file.is_file():
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        if billing_file.is_file():
            billing = json.loads(billing_file.read_text(encoding="utf-8"))
        costs = metrics.get("costs") if isinstance(metrics, dict) else {}
        costs = costs if isinstance(costs, dict) else {}
        rows.append(
            {
                "arm": arm,
                "passed/total": (
                    f"{metrics.get('probes_passed', 0)}/"
                    f"{metrics.get('probes_total', 0)}"
                ),
                "actual_usd": _as_number(costs.get("actual_provider_usd")),
                "key_delta_usd": _as_number(billing.get("billed_key_delta_usd")),
            }
        )
        if not ver.ok:
            all_valid = False
            print(f"verify errors [{arm}]:", ver.errors)
    print("=== memory-lifecycle arms ===")
    print(format_comparison_table(rows))
    print("verify_bundle:", "ok" if all_valid else "failed")
    return 0 if all_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())

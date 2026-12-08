"""CLI for offline-first plain Chat Completions session baselines.

Usage:
    python tools/run_session_baselines_plain.py \
        --config examples/session-baselines-plain/mini.json

Preset constants are shared with the action-task runner; plain adds no new
provider constants. Offline mode never constructs a network client.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import (  # noqa: E402
    DEFAULT_CONTEXT_BUDGET_TOKENS,
    DEFAULT_LANGUAGE,
    DEFAULT_TOP_K,
    MEMORY_INJECTION_TOKEN_BUDGET,
    SessionActionError,
    load_json,
)
from harness.session_plain_baselines import VALID_ARMS, run  # noqa: E402
from tools.run_session_baselines import (  # noqa: E402
    PRESET_MAPPING,
    ensure_api_key,
    resolve_config_path,
    validate_config,
)

DEFAULTS: dict[str, Any] = {
    "schema_version": 1,
    "name": "session-plain",
    "arms": list(VALID_ARMS),
    "preset": None,
    "corpus": None,
    "sessions": None,
    "rubric": None,
    "out_dir": None,
    "provider": "recording_mock",
    "model": None,
    "language": DEFAULT_LANGUAGE,
    "top_k": DEFAULT_TOP_K,
    "context_budget_tokens": DEFAULT_CONTEXT_BUDGET_TOKENS,
    "memory_injection_budget_tokens": MEMORY_INJECTION_TOKEN_BUDGET,
    "max_actions": 12,
    "max_output_tokens": 4096,
    "reasoning_effort": None,
    "route": None,
    "allow_fallbacks": False,
    "temperature": 0.0,
    "timeout_s": 120.0,
    "input_rate_usd_per_million": 0.0,
    "output_rate_usd_per_million": 0.0,
    "mode": "offline",
    "budget_cap_usd": "0.00",
    "max_calls": None,
    "allow_live": False,
    "mock_reject_probe_ids": [],
    "base_url": "https://openrouter.ai/api/v1",
    "api_key_env": "OPENROUTER_API_KEY",
    "openrouter_token_file": None,
}


def load_config(path: str | Path) -> dict[str, Any]:
    """Merge a preset (base) with the explicit config overlay (override)."""

    overlay = load_json(path)
    preset: dict[str, Any] = {}
    preset_path = overlay.get("preset")
    if preset_path:
        preset = load_json(resolve_config_path(str(preset_path)))
    config = dict(DEFAULTS)
    for preset_key, target_key in PRESET_MAPPING.items():
        if preset_key in preset:
            config[target_key] = preset[preset_key]
    if "provider" in preset:
        config["provider"] = preset["provider"]
    config.update(overlay)
    config["mode"] = str(config["mode"])
    if "provider" not in overlay and "provider" not in preset:
        config["provider"] = (
            "openai_compatible" if config["mode"] == "live" else "recording_mock"
        )
    config["provider"] = str(config["provider"])
    for key in ("sessions", "rubric", "out_dir"):
        if not config.get(key):
            raise SessionActionError(f"config is missing {key}")
    config["name"] = str(config["name"])
    config["arms"] = [arm for arm in config["arms"] if arm in VALID_ARMS]
    if not config["arms"]:
        raise SessionActionError("no valid arms in config")
    config["language"] = str(config["language"])
    for key in (
        "max_actions",
        "max_output_tokens",
        "top_k",
        "context_budget_tokens",
        "memory_injection_budget_tokens",
    ):
        config[key] = int(config[key])
    config["max_calls"] = (
        None if config["max_calls"] is None else int(config["max_calls"])
    )
    config["timeout_s"] = float(config["timeout_s"])
    config["temperature"] = float(config["temperature"])
    config["budget_cap_usd"] = float(config["budget_cap_usd"])
    config["input_rate_usd_per_million"] = float(config["input_rate_usd_per_million"])
    config["output_rate_usd_per_million"] = float(config["output_rate_usd_per_million"])
    config["mock_reject_probe_ids"] = sorted(set(config["mock_reject_probe_ids"] or []))
    validate_config(config)
    return config


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to the JSON run config")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    config = load_config(args.config)
    ensure_api_key(config)
    summary = run(config)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

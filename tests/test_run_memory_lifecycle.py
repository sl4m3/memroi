"""Offline tests for the unified memory-lifecycle runner helpers."""

from __future__ import annotations

import importlib.util
import json
from decimal import Decimal
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = ROOT / "tools" / "run_memory_lifecycle.py"
_spec = importlib.util.spec_from_file_location("run_memory_lifecycle", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
runner: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

EXPECTED_ARMS = ["no_memory", "sqlite_fts5", "raw_history"]
REMOVED_HOST_KEYS = (
    "ledgermind_root",
    "core_binary",
    "lab_config",
    "inference_token_file",
    "embedding_base_url",
)


def _config_payload(tmp_path: Path, **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": 1,
        "out_dir": str(tmp_path / "out"),
        "name": "unified-test",
        "resume": False,
        "corpus": "data/memory-lifecycle-2026-11-22/corpus.json",
        "rubric": "data/memory-lifecycle-2026-11-22/rubric.json",
        "scenarios": ["E2"],
        "concurrency": 1,
        "repeats": 1,
        "budget_cap_usd": "0.20",
        "model": "meta/muse-ember",
        "route": "google-vertex/global",
        "agent_max_tokens": 4096,
        "memory_max_tokens": 8000,
        "max_actions": 12,
        "generation_concurrency": 50,
        "arms": list(EXPECTED_ARMS),
        "openrouter_token_file": str(tmp_path / "openrouter.token"),
        "sessions": "data/memory-lifecycle-2026-11-22/sessions.json",
        "base_url": "https://openrouter.ai/api/v1",
        "agent_reasoning_effort": "low",
        "memory_reasoning_effort": "minimal",
        "temperature": 0.0,
        "timeout_s": 120,
        "top_k": 8,
        "injection_budget_tokens": 4096,
        "context_budget_tokens": 1000000,
        "input_rate_usd_per_million": 0.10,
        "output_rate_usd_per_million": 0.50,
    }
    payload.update(overrides)
    return payload


def _write_config(tmp_path: Path, **overrides: object) -> Path:
    path = tmp_path / "run_config.json"
    path.write_text(
        json.dumps(_config_payload(tmp_path, **overrides), indent=2), encoding="utf-8"
    )
    return path


def test_cli_has_only_config() -> None:
    parser = runner.build_arg_parser()
    assert parser.parse_args(["--config", "run.json"]).config == "run.json"
    for old_flag in ("--out-dir", "--scenarios", "--arms", "--resume"):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args([old_flag, "value"])
        assert exc.value.code == 2


def test_config_validation(tmp_path: Path) -> None:
    cfg = runner.load_run_config(_write_config(tmp_path))
    assert cfg["arms"] == EXPECTED_ARMS
    assert cfg["budget_cap_usd"] == Decimal("0.20")
    assert cfg["repeats"] == 1
    assert set(cfg) == set(runner.ALL_CONFIG_KEYS)

    with pytest.raises(ValueError, match="unknown arm"):
        runner.load_run_config(_write_config(tmp_path, arms=["mem0"]))
    with pytest.raises(ValueError, match="must not contain duplicates"):
        runner.load_run_config(_write_config(tmp_path, arms=["no_memory", "no_memory"]))
    with pytest.raises(ValueError, match="--repeats > 1 is not supported"):
        runner.load_run_config(_write_config(tmp_path, repeats=2))
    with pytest.raises(ValueError, match="use \\*_token_file"):
        runner.load_run_config(_write_config(tmp_path, openrouter_token="secret"))

    payload = _config_payload(tmp_path)
    payload.pop("max_actions")
    path = tmp_path / "incomplete.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing run config keys: max_actions"):
        runner.load_run_config(path)

    payload = _config_payload(tmp_path)
    payload.pop("openrouter_token_file")
    path = tmp_path / "no-token.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(
        ValueError, match="missing run config keys: openrouter_token_file"
    ):
        runner.load_run_config(path)


def test_host_keys_are_not_part_of_the_runner_config(tmp_path: Path) -> None:
    assert all(key not in runner.ALL_CONFIG_KEYS for key in REMOVED_HOST_KEYS)
    assert not hasattr(runner, "LEDGERMIND_CONFIG_KEYS")
    assert not hasattr(runner, "build_dispatcher_source")
    assert not hasattr(runner, "build_lifecycle_config")
    assert not hasattr(runner, "apply_generation_concurrency")
    for removed in ("HOOKS_ARM", "HOOKS_EMBEDDING_MODEL", "PROXY_KEY"):
        assert not hasattr(runner, removed)

    cfg = runner.load_run_config(_write_config(tmp_path, arms=["no_memory"]))
    assert cfg["arms"] == ["no_memory"]
    assert cfg["openrouter_token_file"].endswith("openrouter.token")
    profiles = runner.build_llm_profiles(cfg)
    assert profiles["embedding"]["model"] == "openai/text-embedding-3-small"


def test_execution_and_profiles_use_config(tmp_path: Path) -> None:
    cfg = runner.load_run_config(_write_config(tmp_path, concurrency=4))
    execution = runner.build_execution_policy(cfg)
    profiles = runner.build_llm_profiles(cfg)

    assert execution["agent_mode"] == "cli_simulator"
    assert execution["max_action_steps"] == 12
    assert execution["injection_token_cap"] == 4096
    assert execution["scenario_concurrency"] == 4
    assert execution["budget_cap_usd"] == Decimal("0.20")
    assert profiles["agent_llm"]["reasoning_effort"] == "low"
    assert profiles["agent_llm"]["max_tokens"] == 4096
    assert profiles["agent_llm"]["temperature"] == 0.0
    assert profiles["memory_llm"]["reasoning_effort"] == "minimal"
    assert profiles["memory_llm"]["max_tokens"] == 8000
    assert profiles["embedding"]["model"] == "openai/text-embedding-3-small"


def test_llm_profile_reasoning_uses_config_with_defaults(tmp_path: Path) -> None:
    cfg = runner.load_run_config(
        _write_config(
            tmp_path,
            agent_reasoning_effort="medium",
            memory_reasoning_effort="high",
        )
    )
    profiles = runner.build_llm_profiles(cfg)
    assert profiles["agent_llm"]["reasoning_effort"] == "medium"
    assert profiles["memory_llm"]["reasoning_effort"] == "high"

    payload = _config_payload(tmp_path)
    payload.pop("agent_reasoning_effort")
    payload.pop("memory_reasoning_effort")
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    legacy = runner.build_llm_profiles(runner.load_run_config(path))
    assert legacy["agent_llm"]["reasoning_effort"] == "low"
    assert legacy["memory_llm"]["reasoning_effort"] == "minimal"


def test_experiment_spec_contains_three_baseline_arms(tmp_path: Path) -> None:
    cfg = runner.load_run_config(_write_config(tmp_path))
    spec = runner.build_experiment_spec(
        cfg,
        corpus_path=tmp_path / "corpus.json",
        rubric_path=tmp_path / "rubric.json",
        scenarios=["E2"],
    )

    assert [arm.adapter for arm in spec.arms] == EXPECTED_ARMS
    assert all(arm.use_proxy is False for arm in spec.arms)
    assert all(arm.base_url is None for arm in spec.arms)
    assert all(arm.api_key_env is None for arm in spec.arms)
    assert spec.execution.agent_mode == "cli_simulator"
    assert spec.execution.max_action_steps == 12


def test_resume_comparison_ignores_resume(tmp_path: Path) -> None:
    cfg = runner.load_run_config(_write_config(tmp_path))
    saved = runner.config_for_save(cfg)
    assert runner.diff_run_configs(cfg, {**saved, "resume": True}) == []
    assert runner.diff_run_configs(cfg, {**saved, "name": "other"}) == ["name"]


def test_comparison_table_lists_every_arm() -> None:
    rows = [
        {
            "arm": arm,
            "passed/total": "0/24",
            "actual_usd": "0.006800",
            "key_delta_usd": "-",
        }
        for arm in EXPECTED_ARMS
    ]
    table = runner.format_comparison_table(rows)
    assert (
        "passed/total" in table and "actual_usd" in table and "key_delta_usd" in table
    )
    for arm in EXPECTED_ARMS:
        assert arm in table

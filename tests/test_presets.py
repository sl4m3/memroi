"""Offline checks for the flat, portable run-config presets."""

from __future__ import annotations

import importlib.util
import json
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
PRESETS = ROOT / "presets"
SCENARIOS = PRESETS / "scenarios"
EXPECTED_ARMS = ["no_memory", "sqlite_fts5", "raw_history"]

_MODULE_PATH = ROOT / "tools" / "run_memory_lifecycle.py"
_spec = importlib.util.spec_from_file_location("run_memory_lifecycle", _MODULE_PATH)
assert _spec is not None and _spec.loader is not None
runner: ModuleType = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def _preset_paths() -> list[Path]:
    return sorted(PRESETS.rglob("*.json"))


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _strings(item)


def _secret_keys(node: Any, path: str = "$") -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            name = str(key)
            lower = name.lower()
            if (
                lower in {"api_key", "openrouter_token", "inference_token"}
                or lower.endswith("_api_key")
                or (lower.endswith("_token") and not lower.endswith("_token_file"))
            ):
                yield f"{path}.{name}"
            yield from _secret_keys(value, f"{path}.{name}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _secret_keys(value, f"{path}[{index}]")


def test_all_presets_load_and_are_portable() -> None:
    paths = _preset_paths()
    assert len(paths) == 14

    for path in paths:
        raw = path.read_text(encoding="utf-8")
        assert "/home/" not in raw, path
        payload = json.loads(raw)
        assert list(_secret_keys(payload)) == [], path
        for value in _strings(payload):
            assert not value.startswith("/"), (path, value)
        cfg = runner.load_run_config(path)
        assert set(cfg) == set(runner.ALL_CONFIG_KEYS)
        assert cfg["arms"] == EXPECTED_ARMS
        assert len(set(cfg["arms"])) == len(EXPECTED_ARMS)
        assert cfg["schema_version"] == 1
        assert cfg["resume"] is False
        assert cfg["repeats"] == 1


def test_all_preset_uses_full_real_corpus() -> None:
    cfg = runner.load_run_config(PRESETS / "all.json")
    real_ids = [
        str(case["id"])
        for case in json.loads(
            (ROOT / "data/memory-lifecycle-2026-11-22/corpus.json").read_text(
                encoding="utf-8"
            )
        )["scenarios"]
    ]

    assert real_ids == [
        "I1",
        "I2",
        "I3",
        "K1",
        "K2",
        "K3",
        "E1",
        "E2",
        "E3",
        "R1",
        "R2",
        "R3",
    ]
    assert cfg["scenarios"] == real_ids
    assert cfg["name"] == "all"
    assert cfg["out_dir"] == "../memroi-runs/all"
    assert cfg["concurrency"] == 4
    assert cfg["budget_cap_usd"] == Decimal("1.00")
    assert cfg["corpus"] == "data/memory-lifecycle-2026-11-22/corpus.json"
    assert cfg["rubric"] == "data/memory-lifecycle-2026-11-22/rubric.json"


def test_scenario_presets_cover_all_ids() -> None:
    files = sorted(SCENARIOS.glob("*.json"))
    assert len(files) == 12
    assert {path.stem for path in files} == {
        "I1",
        "I2",
        "I3",
        "K1",
        "K2",
        "K3",
        "E1",
        "E2",
        "E3",
        "R1",
        "R2",
        "R3",
    }
    for path in files:
        cfg = runner.load_run_config(path)
        assert cfg["scenarios"] == [path.stem]
        assert cfg["name"] == path.stem
        assert cfg["out_dir"] == f"../memroi-runs/{path.stem}"
        assert cfg["concurrency"] == 1
        assert cfg["budget_cap_usd"] == Decimal("0.20")


def test_calibration_preset_uses_mini_corpus() -> None:
    cfg = runner.load_run_config(PRESETS / "calibration.json")

    assert cfg["scenarios"] == ["LF"]
    assert cfg["corpus"] == "examples/mini-15-rounds/corpus.json"
    assert cfg["rubric"] == "examples/mini-15-rounds/rubric.json"
    assert cfg["name"] == "calibration"
    assert cfg["out_dir"] == "../memroi-runs/calibration"
    assert cfg["concurrency"] == 1
    assert cfg["budget_cap_usd"] == Decimal("0.10")


def test_common_values_and_relative_token_path() -> None:
    names: list[str] = []
    out_dirs: list[str] = []
    for path in _preset_paths():
        cfg = runner.load_run_config(path)
        assert cfg["model"] == "meta/muse-ember"
        assert cfg["route"] == "google-vertex/global"
        assert cfg["max_actions"] == 12
        assert cfg["agent_max_tokens"] == 4096
        assert cfg["memory_max_tokens"] == 8000
        assert cfg["generation_concurrency"] == 50
        assert cfg["openrouter_token_file"].startswith("../ledgermind/")
        assert not any(
            key in cfg
            for key in (
                "ledgermind_root",
                "core_binary",
                "lab_config",
                "inference_token_file",
                "embedding_base_url",
            )
        )
        names.append(cfg["name"])
        out_dirs.append(cfg["out_dir"])

    assert len(set(names)) == len(names)
    assert len(set(out_dirs)) == len(out_dirs)


def test_live_parity_constants_in_every_preset() -> None:
    for path in _preset_paths():
        cfg = runner.load_run_config(path)
        expected_sessions = (
            "examples/mini-15-rounds/sessions.json"
            if path.name == "calibration.json"
            else "data/memory-lifecycle-2026-11-22/sessions.json"
        )
        assert cfg["sessions"] == expected_sessions
        assert cfg["base_url"] == "https://openrouter.ai/api/v1"
        assert cfg["agent_reasoning_effort"] == "low"
        assert cfg["memory_reasoning_effort"] == "minimal"
        assert cfg["temperature"] == 0.0
        assert cfg["timeout_s"] == 120
        assert cfg["top_k"] == 8
        assert cfg["injection_budget_tokens"] == 4096
        assert cfg["context_budget_tokens"] == 1000000
        assert cfg["input_rate_usd_per_million"] == 0.1
        assert cfg["output_rate_usd_per_million"] == 0.5
        profiles = runner.build_llm_profiles(cfg)
        assert profiles["agent_llm"]["reasoning_effort"] == "low"
        assert profiles["memory_llm"]["reasoning_effort"] == "minimal"


def test_readme_documents_single_runner() -> None:
    text = (PRESETS / "README.md").read_text(encoding="utf-8")
    for fragment in (
        "run_memory_lifecycle.py --config presets/all.json",
        "scenarios/",
        "calibration.json",
        "no_memory, sqlite_fts5, raw_history",
        "passed/total",
        "платные",
        "sibling",
    ):
        assert fragment in text

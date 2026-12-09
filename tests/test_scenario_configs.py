"""Canonical scenario-config inventory.

The benchmark launches from exactly five shipped scenario configs, all of
them live; live configs must declare their parallelism/budget explicitly
in the scenario file and must enable the semantic judge
``judge_enabled=true`` there (the loader rejects silent DEFAULTS and
literal scoring — see load_config).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import SessionActionError  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

SCENARIOS_DIR = ROOT / "configs" / "scenarios"
CANONICAL = {
    "mini.json",
    "all.json",
    "all-baselines.json",
    "all-mem0.json",
    "all-ledgermind.json",
}
LIVE_FILES = (
    "mini.json",
    "all.json",
    "all-baselines.json",
    "all-mem0.json",
    "all-ledgermind.json",
)
LIVE_BUDGETS = {
    "mini.json": 0.5,
    "all.json": 3.0,
    "all-baselines.json": 1.0,
    "all-mem0.json": 3.0,
    "all-ledgermind.json": 3.0,
}
ALL_FIVE_ARMS = ["no_memory", "raw_history", "sqlite_fts5", "mem0_oss", "ledgermind"]
LIVE_ARMS_BY_FILE = {
    "mini.json": ALL_FIVE_ARMS,
    "all.json": ALL_FIVE_ARMS,
    "all-baselines.json": ["no_memory", "raw_history", "sqlite_fts5"],
    "all-mem0.json": ["mem0_oss"],
    "all-ledgermind.json": ["ledgermind"],
}
MEM0_FILES = {"mini.json", "all.json", "all-mem0.json"}
LEDGERMIND_FILES = {"mini.json", "all.json", "all-ledgermind.json"}


def _raw(name: str) -> dict:
    return json.loads((SCENARIOS_DIR / name).read_text(encoding="utf-8"))


def test_scenario_inventory_is_exactly_the_canonical_five() -> None:
    assert {path.name for path in SCENARIOS_DIR.glob("*.json")} == CANONICAL


def test_scenario_names_and_out_dirs_are_unique() -> None:
    raws = [_raw(name) for name in sorted(CANONICAL)]
    names = [raw["name"] for raw in raws]
    out_dirs = [raw["out_dir"] for raw in raws]
    assert len(names) == len(set(names))
    assert len(out_dirs) == len(set(out_dirs))


@pytest.mark.parametrize("name", LIVE_FILES)
def test_live_scenario_configs_declare_explicit_gates(name: str) -> None:
    raw = _raw(name)
    assert raw["mode"] == "live"
    assert raw["allow_live"] is True
    assert raw["judge_enabled"] is True
    assert raw["workers"] == 4
    if name in LEDGERMIND_FILES:
        assert raw["ledgermind_shards"] == 4
    else:
        assert "ledgermind_shards" not in raw
    assert raw["generation_concurrency"] == 50
    assert float(raw["budget_cap_usd"]) > 0
    assert float(raw["budget_cap_usd"]) == LIVE_BUDGETS[name]
    assert raw["provider_file"]
    assert (SCENARIOS_DIR / raw["provider_file"]).is_file()
    assert raw["arms"] == LIVE_ARMS_BY_FILE[name]
    if name in MEM0_FILES:
        assert raw["mem0_file"]
        assert (SCENARIOS_DIR / raw["mem0_file"]).is_file()
    else:
        assert "mem0_file" not in raw
    if name in LEDGERMIND_FILES:
        assert raw["ledgermind_file"]
        assert (SCENARIOS_DIR / raw["ledgermind_file"]).is_file()
    else:
        assert "ledgermind_file" not in raw


@pytest.mark.parametrize(
    "missing_key", ["workers", "generation_concurrency", "budget_cap_usd"]
)
@pytest.mark.parametrize("as_null", [False, True], ids=["absent", "null"])
def test_loader_rejects_live_config_without_explicit_key(
    tmp_path: Path, missing_key: str, as_null: bool
) -> None:
    raw = _raw("mini.json")
    if as_null:
        raw[missing_key] = None
    else:
        raw.pop(missing_key)
    # Sidecar refs in the shipped file are relative to configs/scenarios/;
    # point them at the real templates in absolute form for the tmp copy.
    for ref_key in ("provider_file", "mem0_file", "ledgermind_file"):
        raw[ref_key] = str(ROOT / "configs" / Path(raw[ref_key]).name)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionActionError, match=missing_key):
        runner.load_config(path)


def _write_tmp_scenario(tmp_path: Path, raw: dict) -> Path:
    # Sidecar refs in the shipped files are relative to configs/scenarios/;
    # point them at the real templates in absolute form for the tmp copy.
    for ref_key in ("provider_file", "mem0_file", "ledgermind_file"):
        if ref_key in raw:
            raw[ref_key] = str(ROOT / "configs" / Path(raw[ref_key]).name)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("as_null", [False, True], ids=["absent", "null"])
def test_loader_rejects_live_ledgermind_config_without_ledgermind_shards(
    tmp_path: Path, as_null: bool
) -> None:
    raw = _raw("mini.json")  # live, ledgermind arm present
    assert raw["ledgermind_shards"] == 4
    if as_null:
        raw["ledgermind_shards"] = None
    else:
        raw.pop("ledgermind_shards")
    path = _write_tmp_scenario(tmp_path, raw)
    with pytest.raises(SessionActionError, match="ledgermind_shards"):
        runner.load_config(path)


@pytest.mark.parametrize("value", [0, "4", True], ids=["zero", "string", "bool"])
def test_loader_rejects_invalid_ledgermind_shards_value(
    tmp_path: Path, value: object
) -> None:
    raw = _raw("mini.json")
    raw["ledgermind_shards"] = value
    path = _write_tmp_scenario(tmp_path, raw)
    with pytest.raises(SessionActionError, match="ledgermind_shards"):
        runner.load_config(path)


def test_live_config_without_ledgermind_arm_loads_without_shards() -> None:
    # The shards gate fires only for live configs carrying the ledgermind
    # arm; other live arms load with the key unset (None).
    for name in ("all-baselines.json", "all-mem0.json"):
        config = runner.load_config(SCENARIOS_DIR / name)
        assert "ledgermind" not in config["arms"]
        assert config["ledgermind_shards"] is None


@pytest.mark.parametrize("judge_enabled", [None, False], ids=["absent", "false"])
def test_loader_rejects_live_config_without_semantic_judge(
    tmp_path: Path, judge_enabled: bool | None
) -> None:
    raw = _raw("mini.json")
    if judge_enabled is None:
        raw.pop("judge_enabled")
    else:
        raw["judge_enabled"] = judge_enabled
    # Sidecar refs in the shipped file are relative to configs/scenarios/;
    # point them at the real templates in absolute form for the tmp copy.
    for ref_key in ("provider_file", "mem0_file", "ledgermind_file"):
        raw[ref_key] = str(ROOT / "configs" / Path(raw[ref_key]).name)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionActionError, match="judge_enabled"):
        runner.load_config(path)

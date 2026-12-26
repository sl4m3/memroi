"""Canonical scenario-config inventory.

The benchmark launches from exactly eighteen shipped scenario configs, all
of them live on the current corpus; live configs must declare their
parallelism/budget explicitly in the scenario file and must enable the
semantic judge ``judge_enabled=true`` there (the loader rejects silent
DEFAULTS and literal scoring — see load_config). ``all-mem0.json``
is the canonical mem0 config (continuous family path) and
``all-reme.json`` its reme twin; ``all-hindsight.json`` is the
hindsight twin; ``all-cognee.json`` is the cognee twin;
``all-claude-mem.json`` is the claude-mem twin;
``all-honcho.json`` is the honcho twin; ``all-memobase.json`` is the
memobase twin; ``all-letta.json`` is the letta twin;
``all-supermemory.json`` is the supermemory twin;
``all-graphiti.json`` is the graphiti twin;
``all-loom.json`` is the loom twin;
``all-langmem.json`` is the langmem twin;
``all-mnemocore.json`` is the mnemocore twin;
``all-kyb-journal.json`` is the kyb_journal twin;
``mini.json`` keeps the synthetic mini fixture by design.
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
    "all-ledgermind.json",
    "all-mem0.json",
    "all-reme.json",
    "all-hindsight.json",
    "all-cognee.json",
    "all-claude-mem.json",
    "all-memobase.json",
    "all-honcho.json",
    "all-letta.json",
    "all-langmem.json",
    "all-supermemory.json",
    "all-graphiti.json",
    "all-loom.json",
    "all-mnemocore.json",
    "all-kyb-journal.json",
}
LIVE_FILES = (
    "mini.json",
    "all.json",
    "all-baselines.json",
    "all-ledgermind.json",
    "all-mem0.json",
    "all-reme.json",
    "all-hindsight.json",
    "all-cognee.json",
    "all-claude-mem.json",
    "all-memobase.json",
    "all-honcho.json",
    "all-letta.json",
    "all-langmem.json",
    "all-supermemory.json",
    "all-graphiti.json",
    "all-loom.json",
    "all-mnemocore.json",
    "all-kyb-journal.json",
)
LIVE_BUDGETS = {
    "mini.json": 3.0,
    "all.json": 3.0,
    "all-baselines.json": 3.0,
    "all-ledgermind.json": 3.0,
    "all-mem0.json": 3.0,
    "all-reme.json": 3.0,
    "all-hindsight.json": 3.0,
    # Owner-raised exception (2026-12-11): the tools cognify projection
    # ($6.5, range 5.2-9.4) does not fit the canonical $3.0 cap.
    "all-cognee.json": 10.0,
    "all-claude-mem.json": 3.0,
    "all-memobase.json": 3.0,
    # Same cap as the cognee twin until a live projection exists.
    "all-honcho.json": 10.0,
    "all-letta.json": 3.0,
    "all-langmem.json": 3.0,
    "all-supermemory.json": 3.0,
    "all-graphiti.json": 3.0,
    "all-loom.json": 3.0,
    "all-mnemocore.json": 3.0,
    "all-kyb-journal.json": 3.0,
}
ALL_SIX_ARMS = [
    "no_memory",
    "raw_history",
    "sqlite_fts5",
    "mem0_oss",
    "ledgermind",
    "reme",
]
LIVE_ARMS_BY_FILE = {
    "mini.json": ALL_SIX_ARMS,
    "all.json": ALL_SIX_ARMS,
    "all-baselines.json": ["no_memory", "raw_history", "sqlite_fts5"],
    "all-ledgermind.json": ["ledgermind"],
    "all-mem0.json": ["mem0_oss"],
    "all-reme.json": ["reme"],
    "all-hindsight.json": ["hindsight"],
    "all-cognee.json": ["cognee"],
    "all-claude-mem.json": ["claude_mem"],
    "all-memobase.json": ["memobase"],
    "all-honcho.json": ["honcho"],
    "all-letta.json": ["letta"],
    "all-langmem.json": ["langmem"],
    "all-supermemory.json": ["supermemory"],
    "all-graphiti.json": ["graphiti"],
    "all-loom.json": ["loom"],
    "all-mnemocore.json": ["mnemocore"],
    "all-kyb-journal.json": ["kyb_journal"],
}
MEM0_FILES = {"mini.json", "all.json", "all-mem0.json"}
LEDGERMIND_FILES = {"mini.json", "all.json", "all-ledgermind.json"}
REME_FILES = {"mini.json", "all.json", "all-reme.json"}
HINDSIGHT_FILES = {"all-hindsight.json"}
COGNEE_FILES = {"all-cognee.json"}
CLAUDE_MEM_FILES = {"all-claude-mem.json"}
MEMOBASE_FILES = {"all-memobase.json"}
HONCHO_FILES = {"all-honcho.json"}
LETTA_FILES = {"all-letta.json"}
LANGMEM_FILES = {"all-langmem.json"}
SUPERMEMORY_FILES = {"all-supermemory.json"}
GRAPHITI_FILES = {"all-graphiti.json"}
LOOM_FILES = {"all-loom.json"}
MNEMOCORE_FILES = {"all-mnemocore.json"}
KYB_JOURNAL_FILES = {"all-kyb-journal.json"}


def _raw(name: str) -> dict:
    return json.loads((SCENARIOS_DIR / name).read_text(encoding="utf-8"))


def test_all_mnemocore_config_loads_with_corpus_paths() -> None:
    config = runner.load_config(SCENARIOS_DIR / "all-mnemocore.json")
    assert config["arms"] == ["mnemocore"]
    assert config["mnemocore_version"] == "8.1.0"
    assert config["mnemocore_file_sha256"]
    assert config["mnemocore"]["tool_mode"] == "read_only_mcp"
    assert config["mnemocore"]["embedder"] is None
    assert config["mnemocore"]["deviations"]


def test_all_kyb_journal_config_loads_with_corpus_paths() -> None:
    config = runner.load_config(SCENARIOS_DIR / "all-kyb-journal.json")
    assert config["arms"] == ["kyb_journal"]
    assert config["kyb_journal_version"] == "0.10.9"
    assert config["kyb_journal_file_sha256"]
    assert config["kyb_journal"]["tool_mode"] == "read_only_mcp"
    assert config["kyb_journal"]["deviations"]


def test_scenario_inventory_is_exactly_the_canonical_eighteen() -> None:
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
    assert raw["workers"] == 12
    # Single-knob parallelism: no *_shards keys in shipped configs;
    # effective shard counts derive from workers in the loader.
    assert "ledgermind_shards" not in raw
    assert "reme_shards" not in raw
    assert "hindsight_shards" not in raw
    assert "generation_concurrency" not in raw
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
    if name in REME_FILES:
        assert raw["reme_file"]
        assert (SCENARIOS_DIR / raw["reme_file"]).is_file()
    else:
        assert "reme_file" not in raw
    if name in HINDSIGHT_FILES:
        assert raw["hindsight_file"]
        assert (SCENARIOS_DIR / raw["hindsight_file"]).is_file()
    else:
        assert "hindsight_file" not in raw
    if name in COGNEE_FILES:
        assert raw["cognee_file"]
        assert (SCENARIOS_DIR / raw["cognee_file"]).is_file()
    else:
        assert "cognee_file" not in raw
    if name in CLAUDE_MEM_FILES:
        assert raw["claude_mem_file"]
        assert (SCENARIOS_DIR / raw["claude_mem_file"]).is_file()
    else:
        assert "claude_mem_file" not in raw
    if name in MEMOBASE_FILES:
        assert raw["memobase_file"]
        assert (SCENARIOS_DIR / raw["memobase_file"]).is_file()
    else:
        assert "memobase_file" not in raw
    if name in HONCHO_FILES:
        assert raw["honcho_file"]
        assert (SCENARIOS_DIR / raw["honcho_file"]).is_file()
    else:
        assert "honcho_file" not in raw
    if name in LETTA_FILES:
        assert raw["letta_file"]
        assert (SCENARIOS_DIR / raw["letta_file"]).is_file()
    else:
        assert "letta_file" not in raw
    if name in LANGMEM_FILES:
        assert raw["langmem_file"]
        assert (SCENARIOS_DIR / raw["langmem_file"]).is_file()
    else:
        assert "langmem_file" not in raw
    if name in SUPERMEMORY_FILES:
        assert raw["supermemory_file"]
        assert (SCENARIOS_DIR / raw["supermemory_file"]).is_file()
    else:
        assert "supermemory_file" not in raw
    if name in GRAPHITI_FILES:
        assert raw["graphiti_file"]
        assert (SCENARIOS_DIR / raw["graphiti_file"]).is_file()
    else:
        assert "graphiti_file" not in raw
    if name in LOOM_FILES:
        assert raw["loom_file"]
        assert (SCENARIOS_DIR / raw["loom_file"]).is_file()
    else:
        assert "loom_file" not in raw
    if name in MNEMOCORE_FILES:
        assert raw["mnemocore_file"]
        assert (SCENARIOS_DIR / raw["mnemocore_file"]).is_file()
    else:
        assert "mnemocore_file" not in raw
    if name in KYB_JOURNAL_FILES:
        assert raw["kyb_journal_file"]
        assert (SCENARIOS_DIR / raw["kyb_journal_file"]).is_file()
    else:
        assert "kyb_journal_file" not in raw


@pytest.mark.parametrize("missing_key", ["workers", "budget_cap_usd"])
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
    for ref_key in ("provider_file", "mem0_file", "ledgermind_file", "reme_file"):
        if ref_key in raw:
            raw[ref_key] = str(ROOT / "configs" / Path(raw[ref_key]).name)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionActionError, match=missing_key):
        runner.load_config(path)


def _write_tmp_scenario(tmp_path: Path, raw: dict) -> Path:
    # Sidecar refs in the shipped files are relative to configs/scenarios/;
    # point them at the real templates in absolute form for the tmp copy.
    for ref_key in (
        "provider_file",
        "mem0_file",
        "ledgermind_file",
        "reme_file",
        "hindsight_file",
        "cognee_file",
        "claude_mem_file",
        "memobase_file",
        "honcho_file",
        "letta_file",
        "langmem_file",
        "supermemory_file",
        "graphiti_file",
        "loom_file",
        "mnemocore_file",
        "kyb_journal_file",
    ):
        if ref_key in raw:
            raw[ref_key] = str(ROOT / "configs" / Path(raw[ref_key]).name)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path


def test_live_ledgermind_shards_derived_from_workers(tmp_path: Path) -> None:
    # No ledgermind_shards key in the shipped config: the loader
    # derives the effective shard count from workers (12).
    raw = _raw("mini.json")  # live, ledgermind arm present
    assert "ledgermind_shards" not in raw
    assert raw["workers"] == 12
    path = _write_tmp_scenario(tmp_path, raw)
    config = runner.load_config(path)
    assert config["ledgermind_shards"] == 12
    assert runner._ledgermind_shards_of(config) == 12


@pytest.mark.parametrize("value", [0, "4", True], ids=["zero", "string", "bool"])
def test_loader_rejects_invalid_ledgermind_shards_value(
    tmp_path: Path, value: object
) -> None:
    raw = _raw("mini.json")
    raw["ledgermind_shards"] = value
    path = _write_tmp_scenario(tmp_path, raw)
    with pytest.raises(SessionActionError, match="ledgermind_shards"):
        runner.load_config(path)


def test_offline_ledgermind_without_shards_loads_as_one_family_shard() -> None:
    # Offline ledgermind configs may omit ledgermind_shards; the
    # effective count derives from workers (1 here), so the family
    # runner uses a single shard. Offline validation requires a
    # test factory seam, injected here exactly like the sharding
    # tests do.
    config = runner.load_config(SCENARIOS_DIR / "mini.json")
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        ledgermind_shards=None,
        arms=["ledgermind"],
        judge_enabled=False,
    )
    config["_ledgermind_server_factory"] = lambda resolved: None
    config["_ledgermind_backend_factory"] = lambda resolved: None
    config.pop("_mem0_config", None)
    config["mem0_file"] = None
    runner.validate_config(config)
    assert runner._ledgermind_shards_of(config) == 1
    jobs, _hashes, _derived = runner.build_jobs(config)
    families = runner._ledgermind_families(jobs)
    assignment = runner._assign_ledgermind_families(
        families, runner._ledgermind_shards_of(config) or 1
    )
    assert len(assignment) == 1
    assert [fam["scenario_id"] for fam in assignment[0]] == [
        fam["scenario_id"] for fam in families
    ]


def test_live_config_without_ledgermind_arm_loads_without_shards() -> None:
    # No *_shards keys anywhere in shipped configs: the loaded
    # effective value derives from workers (12) even for configs
    # without the ledgermind arm (the value is simply unused there).
    for name in ("all-baselines.json", "all-mem0.json"):
        config = runner.load_config(SCENARIOS_DIR / name)
        assert "ledgermind" not in config["arms"]
        assert config["ledgermind_shards"] == 12
        assert runner._ledgermind_shards_of(config) == config["workers"]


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
    for ref_key in ("provider_file", "mem0_file", "ledgermind_file", "reme_file"):
        raw[ref_key] = str(ROOT / "configs" / Path(raw[ref_key]).name)
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionActionError, match="judge_enabled"):
        runner.load_config(path)


def test_live_reme_shards_derived_from_workers(tmp_path: Path) -> None:
    # No reme_shards key in the shipped config: effective shards
    # derive from workers (12) in the loader.
    raw = _raw("all-reme.json")  # live, reme arm present
    assert "reme_shards" not in raw
    assert raw["workers"] == 12
    path = _write_tmp_scenario(tmp_path, raw)
    config = runner.load_config(path)
    assert config["reme_shards"] == 12
    assert runner._reme_shards_of(config) == 12


@pytest.mark.parametrize("value", [0, "4", True], ids=["zero", "string", "bool"])
def test_loader_rejects_invalid_reme_shards_value(
    tmp_path: Path, value: object
) -> None:
    raw = _raw("all-reme.json")
    raw["reme_shards"] = value
    path = _write_tmp_scenario(tmp_path, raw)
    with pytest.raises(SessionActionError, match="reme_shards"):
        runner.load_config(path)


def test_all_mem0_config_loads_with_corpus_paths() -> None:
    # Canonical continuous-family mem0 config: judge-only scoring,
    # explicit parallelism/budget, current-corpus data paths that exist.
    config = runner.load_config(SCENARIOS_DIR / "all-mem0.json")
    assert config["arms"] == ["mem0_oss"]
    assert config["judge_enabled"] is True
    assert config["workers"] == 12
    assert "generation_concurrency" not in config
    assert float(config["budget_cap_usd"]) == 3.0
    assert config["top_k"] == 8
    assert config["memory_injection_budget_tokens"] == 4096
    for key in ("corpus", "sessions", "rubric"):
        assert "memory-lifecycle-2026-11-22" in str(config[key])
        assert (ROOT / str(config[key])).is_file()


def test_all_reme_config_loads_with_corpus_paths() -> None:
    # Canonical continuous-family reme config: judge-only scoring,
    # explicit parallelism/budget/shards, current-corpus paths that exist.
    config = runner.load_config(SCENARIOS_DIR / "all-reme.json")
    assert config["arms"] == ["reme"]
    assert config["judge_enabled"] is True
    assert config["workers"] == 12
    assert "generation_concurrency" not in config
    assert float(config["budget_cap_usd"]) == 3.0
    assert config["top_k"] == 8
    assert config["memory_injection_budget_tokens"] == 4096
    assert config["reme_shards"] == 12
    assert config["_reme_config"] is not None
    assert config["reme"]["probe_read_path"] == "hook_fork_recall_only"
    for key in ("corpus", "sessions", "rubric"):
        assert "memory-lifecycle-2026-11-22" in str(config[key])
        assert (ROOT / str(config[key])).is_file()


def test_all_hindsight_config_loads_with_corpus_paths() -> None:
    # Canonical continuous-family hindsight config: judge-only scoring,
    # explicit parallelism/budget, current-corpus paths that exist.
    config = runner.load_config(SCENARIOS_DIR / "all-hindsight.json")
    assert config["arms"] == ["hindsight"]
    assert config["judge_enabled"] is True
    assert config["workers"] == 12
    assert "generation_concurrency" not in config
    assert float(config["budget_cap_usd"]) == 3.0
    assert config["top_k"] == 8
    assert config["memory_injection_budget_tokens"] == 4096
    assert config["_hindsight_config"] is not None
    assert config["hindsight"]["probe_read_path"] == "plugin_hook_fork_recall_only"
    assert config["hindsight"]["topology"] == "one_server"
    for key in ("corpus", "sessions", "rubric"):
        assert "memory-lifecycle-2026-11-22" in str(config[key])
        assert (ROOT / str(config[key])).is_file()


def test_all_cognee_config_loads_with_corpus_paths() -> None:
    # Canonical continuous-family cognee config: judge-only scoring,
    # explicit parallelism/budget, current-corpus paths that exist.
    config = runner.load_config(SCENARIOS_DIR / "all-cognee.json")
    assert config["arms"] == ["cognee"]
    assert config["judge_enabled"] is True
    assert config["workers"] == 12
    assert "generation_concurrency" not in config
    # Owner-raised exception (2026-12-11): tools cognify projection
    # $6.5 does not fit the canonical $3.0 cap; barrier raised after
    # the posttooluse smoke I1-P2 hit the 600s barrier timeout.
    assert float(config["budget_cap_usd"]) == 10.0
    assert config["_cognee_config"].limits.barrier_timeout_s == 2400
    assert config["_cognee_config"].limits.barrier_turn_allowance_s == 90
    assert config["top_k"] == 8
    assert config["memory_injection_budget_tokens"] == 4096
    assert config["_cognee_config"] is not None
    assert config["cognee"]["probe_read_path"] == "plugin_hook_fork_recall_only"
    assert config["cognee"]["topology"] == "one_server"
    assert config["cognee"]["plugin"]["version"] == "1.8.2"
    for key in ("corpus", "sessions", "rubric"):
        assert "memory-lifecycle-2026-11-22" in str(config[key])
        assert (ROOT / str(config[key])).is_file()


def test_all_honcho_config_loads_with_corpus_paths() -> None:
    # Canonical continuous-family honcho config: local self-hosted
    # server only, judge-only scoring, current-corpus paths that exist.
    config = runner.load_config(SCENARIOS_DIR / "all-honcho.json")
    assert config["arms"] == ["honcho"]
    assert config["judge_enabled"] is True
    assert config["workers"] == 12
    assert float(config["budget_cap_usd"]) == 10.0
    assert config["top_k"] == 8
    assert config["memory_injection_budget_tokens"] == 4096
    resolved = config["_honcho_config"]
    assert resolved is not None
    assert resolved.server_version == "3.8.0"
    assert resolved.embedding_dimensions == 1536
    assert (
        config["honcho"]["probe_read_path"]
        == "plugin_hook_fork_recall_plus_honcho_tools"
    )
    assert config["honcho"]["topology"] == "one_server"
    assert config["honcho"]["plugin"]["version"] == "0.1.1"
    assert "honcho.dev" not in json.dumps(resolved.redacted_dict())
    for key in ("corpus", "sessions", "rubric"):
        assert "memory-lifecycle-2026-11-22" in str(config[key])
        assert (ROOT / str(config[key])).is_file()


def test_all_loom_config_gated_until_pin_bump_then_loads(tmp_path: Path) -> None:
    # Shipped pin 1.4.2: load_config (which validates) refuses the live
    # scenario at the mechanical >=1.5.0 gate (plan phase A). Resolution
    # itself is proven on a tmp copy bumped to 1.5.0 — the same bump
    # phase B applies to configs/loom.json.
    with pytest.raises(SessionActionError, match=r"1\.5\.0"):
        runner.load_config(SCENARIOS_DIR / "all-loom.json")
    raw = _raw("all-loom.json")
    loom_raw = json.loads((ROOT / "configs" / "loom.json").read_text(encoding="utf-8"))
    loom_raw["server"]["version"] = "1.5.0"
    for key in ("image", "extractor_image"):
        loom_raw["server"][key]["tag"] = "1.5.0"
        loom_raw["server"][key]["digest"] = "sha256:" + "d" * 64
    loom_path = tmp_path / "loom.json"
    loom_path.write_text(json.dumps(loom_raw), encoding="utf-8")
    raw["provider_file"] = str(ROOT / "configs" / "provider.json")
    raw["loom_file"] = str(loom_path)
    raw["out_dir"] = str(tmp_path / "out")
    scenario_path = tmp_path / "scenario.json"
    scenario_path.write_text(json.dumps(raw), encoding="utf-8")
    config = runner.load_config(scenario_path)
    assert config["arms"] == ["loom"]
    assert config["judge_enabled"] is True
    assert config["workers"] == 12
    assert float(config["budget_cap_usd"]) == 3.0
    resolved = config["_loom_config"]
    assert resolved is not None
    assert resolved.server_version == "1.5.0"
    # llm null -> the run's provider model and endpoint (pre-routing).
    assert resolved.llm_model == config["model"]
    assert resolved.llm_base_url == str(config["base_url"]).rstrip("/")
    assert (
        config["loom"]["probe_read_path"]
        == "sessionstart_primer_plus_mcp_readonly_tools"
    )
    assert config["loom"]["topology"] == "one_server_per_run_namespace_per_family"
    assert config["loom"]["metering"]["embedding_dimensions"] == 2048
    for key in ("corpus", "sessions", "rubric"):
        assert (ROOT / config[key]).is_file()


def test_all_graphiti_config_loads_with_corpus_paths() -> None:
    config = runner.load_config(SCENARIOS_DIR / "all-graphiti.json")
    assert config["arms"] == ["graphiti"]
    assert config["judge_enabled"] is True
    assert config["workers"] == 12
    assert config["memory_injection_budget_tokens"] == 4096
    resolved = config["_graphiti_config"]
    assert resolved.core_version == "0.32.0"
    assert resolved.mcp_version == "1.1.5"
    assert resolved.db_provider == "falkordb"
    # llm null -> the run's provider model and endpoint (pre-routing).
    assert resolved.llm_model == config["model"]
    assert resolved.llm_base_url == str(config["base_url"]).rstrip("/")
    assert config["graphiti"]["topology"] == "one_graph_per_family"
    for key in ("corpus", "sessions", "rubric"):
        assert (ROOT / config[key]).is_file()

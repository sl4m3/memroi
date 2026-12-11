"""Offline tests for the Graphiti arm (no FalkorDB, no network).

The live client (graphiti-core + the MCP server's own factories) is
replaced by a fake through the backend's ``client_factory`` seam; the
metering proxy by a fake with ``snapshot()``. The runner test drives
the canonical runner on the mini config end to end with those seams.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import graphiti_backend as gb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

GRAPHITI_JSON = ROOT / "configs" / "graphiti.json"
MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
RUN_URL = "https://api.meta.ai/v1"
RUN_MODEL = "muse-ember-1.1"
COST_PER_EPISODE = 0.002


def _raw() -> dict[str, Any]:
    return json.loads(GRAPHITI_JSON.read_text(encoding="utf-8"))


def _resolved(**overrides: Any) -> gb.ResolvedGraphitiConfig:
    raw = _raw()
    for dotted, value in overrides.items():
        section, key = dotted.split(".")
        raw[section][key] = value
    return gb.validate_graphiti_config(raw, run_base_url=RUN_URL, run_model=RUN_MODEL)


class FakeMeter:
    """Counts one LLM call and one embedding per episode/search."""

    def __init__(self) -> None:
        self.state = {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
        }
        self.lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return dict(self.state)

    def charge(self, *, llm: bool) -> None:
        with self.lock:
            if llm:
                self.state["llm_calls"] += 3
                self.state["llm_prompt_tokens"] += 300
                self.state["llm_completion_tokens"] += 30
                self.state["llm_cost_usd"] += COST_PER_EPISODE
            self.state["embedding_calls"] += 1
            self.state["embedding_tokens"] += 10


class FakeClient:
    def __init__(self, meter: FakeMeter | None = None, *, metered: bool = True) -> None:
        self.meter = meter
        self.metered = metered
        self.episodes: list[dict[str, Any]] = []
        self.queries: list[str] = []
        self.fail_add = False
        self.fail_search = False
        self.closed = False
        self.facts: list[dict[str, Any]] = []
        self.nodes: list[dict[str, Any]] = []

    def add_episode(self, **kwargs: Any) -> dict[str, int]:
        if self.fail_add:
            raise RuntimeError("falkordb down")
        self.episodes.append(kwargs)
        if self.meter is not None and self.metered:
            self.meter.charge(llm=True)
        return {"nodes": 2, "edges": 1}

    def search_facts(self, query: str, limit: int) -> list[dict[str, Any]]:
        if self.fail_search:
            raise RuntimeError("search broke")
        self.queries.append(query)
        if self.meter is not None:
            self.meter.charge(llm=False)
        if self.facts:
            return self.facts[:limit]
        return [
            {
                "fact": f"{ep['name']}: {ep['body'][:40]}",
                "valid_at": ep["reference_time"],
                "invalid_at": None,
            }
            for ep in self.episodes
        ][:limit]

    def search_nodes(self, query: str, limit: int) -> list[dict[str, Any]]:
        if self.nodes:
            return self.nodes[:limit]
        return [{"name": "memroi", "summary": "benchmark repository"}][:limit]

    def build_communities(self) -> int:
        return 1

    def close(self) -> None:
        self.closed = True


class Guard:
    def __init__(self, max_reserves: int | None = None) -> None:
        self.reserved = 0
        self.cost = 0.0
        self.max_reserves = max_reserves

    def reserve(self) -> None:
        if self.max_reserves is not None and self.reserved >= self.max_reserves:
            raise RuntimeError("budget exhausted")
        self.reserved += 1

    def record_cost(self, usd: float) -> None:
        self.cost += usd


def _backend(
    client: FakeClient,
    *,
    resolved: gb.ResolvedGraphitiConfig | None = None,
    meter: FakeMeter | None = None,
    guard: Guard | None = None,
    budget: int = 4096,
    run_counter: dict[str, int] | None = None,
) -> gb.GraphitiBackend:
    return gb.GraphitiBackend(
        resolved or _resolved(),
        scenario_id="E2",
        budget_tokens=budget,
        run_token="tok12345",
        run_counter=run_counter,
        guard=guard,
        meter=meter,
        client_factory=lambda cfg, **kw: client,
    )


def _record(ordinal: int, *, ts: float | None = 1_780_000_000.0, tool: bool = True):
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"fix bug {ordinal}"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "function": {"name": "shell"}}],
        },
    ]
    if tool:
        messages.append({"role": "tool", "content": "pytest output ..."})
    messages.append({"role": "assistant", "content": f"done {ordinal}"})
    if ts is not None:
        for offset, message in enumerate(messages):
            message["timestamp"] = ts + ordinal * 100 + offset
    return {"round_id": f"E2-r{ordinal}", "ordinal": ordinal, "messages": messages}


# -- config -------------------------------------------------------------------


def test_shipped_config_resolves_run_model_and_pins() -> None:
    resolved = _resolved()
    assert resolved.core_version == gb.GRAPHITI_CORE_VERSION == "0.32.0"
    assert resolved.mcp_version == gb.GRAPHITI_MCP_VERSION == "1.1.5"
    assert resolved.mcp_commit == "231ebdcf6409c7e9bcf57bea328108cd64297777"
    assert set(resolved.mcp_file_sha256) == set(gb._MCP_FILES)
    assert resolved.llm_model == RUN_MODEL
    assert resolved.llm_base_url == RUN_URL
    # MCP server defaults
    assert resolved.llm_temperature is None
    assert resolved.llm_max_tokens == 4096
    assert resolved.llm_structured_output_mode == "json_schema"
    assert resolved.semaphore_limit == 10
    assert resolved.max_facts == 10 and resolved.max_nodes == 10
    assert resolved.update_communities is False
    assert resolved.build_communities_after_stage is False
    assert resolved.db_port == 6379
    assert resolved.image_ref.startswith("falkordb/falkordb:v4.24.0@sha256:")


def test_redacted_dict_holds_references_never_secret_values(monkeypatch) -> None:
    monkeypatch.setenv("MODEL_API_KEY", "sk-super-secret")
    monkeypatch.setenv("FALKORDB_PASSWORD", "db-secret")
    dumped = json.dumps(_resolved().redacted_dict())
    assert "sk-super-secret" not in dumped
    assert "db-secret" not in dumped
    assert '"api_key_env": "MODEL_API_KEY"' in dumped
    assert '"password_env": "FALKORDB_PASSWORD"' in dumped


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda raw: raw.update(extra=1), "unknown keys"),
        (lambda raw: raw["graphiti_core"].update(version="0.32.1"), "adapter pin"),
        (lambda raw: raw["mcp_server"].update(version="2.0.0"), "adapter pin"),
        (
            lambda raw: raw["mcp_server"]["file_sha256"].update(
                {"src/config/schema.py": "nope"}
            ),
            "sha256",
        ),
        (
            lambda raw: raw["mcp_server"]["file_sha256"].pop("config/config.yaml"),
            "pin exactly",
        ),
        (lambda raw: raw["database"].update(provider="neo4j"), "falkordb"),
        (lambda raw: raw["llm"].update(structured_output_mode="tools"), "structured"),
        (lambda raw: raw["recall"].update(max_facts=0), "max_facts"),
        (
            lambda raw: raw["llm"].update(api_key_env=None, api_key_token_file=None),
            "api_key",
        ),
    ],
)
def test_config_rejects_bad_values(mutate, message) -> None:
    raw = copy.deepcopy(_raw())
    mutate(raw)
    with pytest.raises(SessionActionError, match=message):
        gb.validate_graphiti_config(raw, run_base_url=RUN_URL, run_model=RUN_MODEL)


def test_config_requires_a_model_when_llm_model_is_null() -> None:
    with pytest.raises(SessionActionError, match="no model"):
        gb.validate_graphiti_config(_raw(), run_base_url=RUN_URL, run_model=None)


# -- rendering ------------------------------------------------------------------


def test_render_episode_keeps_dialogue_and_real_time() -> None:
    episode = gb.render_episode(_record(3))
    assert episode is not None
    assert episode.name == "E2-r3"
    assert episode.body == "user: fix bug 3\nassistant: done 3"
    assert episode.tool_messages_skipped == 2  # tool call + tool result
    assert episode.reference_time_source == "recorded"
    assert episode.reference_time == datetime.fromtimestamp(
        1_780_000_300.0, tz=timezone.utc
    )


def test_render_episode_logical_clock_without_timestamps() -> None:
    episode = gb.render_episode(_record(2, ts=None))
    assert episode is not None
    assert episode.reference_time_source == "logical"
    assert episode.reference_time == datetime.fromtimestamp(
        gb._LOGICAL_EPOCH + 120.0, tz=timezone.utc
    )


def test_render_episode_without_dialogue_is_none() -> None:
    record = {
        "round_id": "E2-r1",
        "ordinal": 1,
        "messages": [{"role": "tool", "content": "x"}],
    }
    assert gb.render_episode(record) is None


def test_group_id_is_safe_for_graphiti_and_falkordb() -> None:
    group = gb.group_id_for("tok", "scenario E2/p.1")
    assert group == "memroi-tok-scenario_E2_p_1"


# -- ingest -----------------------------------------------------------------------


def test_ingest_writes_one_episode_per_round_in_order_and_settles_cost() -> None:
    meter = FakeMeter()
    client = FakeClient(meter)
    guard = Guard()
    backend = _backend(client, meter=meter, guard=guard)
    result = backend.ingest_rounds([_record(1), _record(2)])
    assert result == {"episodes": 2}
    assert [ep["name"] for ep in client.episodes] == ["E2-r1", "E2-r2"]
    assert client.episodes[0]["reference_time"] < client.episodes[1]["reference_time"]
    assert client.episodes[0]["source_description"] == "coding agent conversation"
    assert guard.reserved == 2
    assert guard.cost == pytest.approx(2 * COST_PER_EPISODE)
    stats = backend.stats()
    assert stats["episodes"] == 2
    assert stats["extraction_calls"] == 6
    assert stats["tool_messages_skipped"] == 4
    assert stats["nodes_written"] == 4 and stats["edges_written"] == 2
    assert stats["group_id"] == "memroi-tok12345-E2"


def test_ingest_rejects_duplicate_round_ids() -> None:
    backend = _backend(FakeClient())
    backend.ingest_rounds([_record(1)])
    with pytest.raises(MemoryBackendError, match="duplicate"):
        backend.ingest_rounds([_record(1)])


def test_ingest_skips_dialogue_free_records_without_reserving() -> None:
    guard = Guard()
    client = FakeClient()
    backend = _backend(client, guard=guard)
    empty = {"round_id": "E2-r9", "ordinal": 9, "messages": []}
    assert backend.ingest_rounds([empty]) == {"episodes": 0}
    assert guard.reserved == 0
    assert backend.stats()["empty_records"] == 1


def test_ingest_failure_is_memory_backend_error() -> None:
    client = FakeClient()
    client.fail_add = True
    backend = _backend(client)
    with pytest.raises(MemoryBackendError, match="add_episode failed"):
        backend.ingest_rounds([_record(1)])
    assert "falkordb down" in backend.stats()["error"]


def test_family_and_run_episode_caps() -> None:
    resolved = _resolved(**{"limits.max_episodes_per_family": 1})
    backend = _backend(FakeClient(), resolved=resolved)
    backend.ingest_rounds([_record(1)])
    with pytest.raises(MemoryBackendError, match="per family"):
        backend.ingest_rounds([_record(2)])
    assert backend.stats()["cap_exceeded"] is True

    resolved = _resolved(**{"limits.max_episodes_per_run": 1})
    counter = {"episodes": 1}
    other = _backend(FakeClient(), resolved=resolved, run_counter=counter)
    with pytest.raises(MemoryBackendError, match="per run"):
        other.ingest_rounds([_record(1)])


def test_budget_guard_rejection_is_memory_backend_error() -> None:
    backend = _backend(FakeClient(), guard=Guard(max_reserves=0))
    with pytest.raises(MemoryBackendError, match="budget guard"):
        backend.ingest_rounds([_record(1)])


def test_unmetered_episode_is_refused() -> None:
    meter = FakeMeter()
    backend = _backend(FakeClient(meter, metered=False), meter=meter)
    with pytest.raises(MemoryBackendError, match="no LLM call"):
        backend.ingest_rounds([_record(1)])


def test_communities_built_after_stage_only_when_enabled() -> None:
    resolved = _resolved(**{"graphiti.build_communities_after_stage": True})
    backend = _backend(FakeClient(), resolved=resolved)
    backend.ingest_rounds([_record(1)])
    assert backend.stats()["community_builds"] == 1
    default = _backend(FakeClient())
    default.ingest_rounds([_record(1)])
    assert default.stats()["community_builds"] == 0


# -- recall -----------------------------------------------------------------------


def test_recall_renders_facts_then_entities_in_core_layout() -> None:
    client = FakeClient()
    backend = _backend(client)
    backend.ingest_rounds([_record(1)])
    memory = backend.recall("fix the bug")
    assert client.queries == ["fix the bug"]
    assert memory.text.startswith("FACTS and ENTITIES represent relevant context")
    assert memory.item_count == 2
    assert memory.chunks[0].startswith("FACT ")
    assert '"invalid_at": "Present"' in memory.chunks[0]
    assert memory.chunks[1].startswith("ENTITY ")
    assert memory.diagnostics["facts_kept"] == 1
    assert memory.diagnostics["nodes_kept"] == 1
    assert memory.tokens <= 4096


def test_recall_packs_whole_items_into_budget() -> None:
    client = FakeClient()
    client.facts = [
        {"fact": "x " * 200, "valid_at": "2026-01-01", "invalid_at": None}
        for _ in range(10)
    ]
    backend = _backend(client, budget=600)
    memory = backend.recall("q")
    assert memory.tokens <= 600
    assert memory.omitted_count > 0
    assert all(chunk in memory.text for chunk in memory.chunks)


def test_recall_failure_is_memory_backend_error() -> None:
    client = FakeClient()
    client.fail_search = True
    backend = _backend(client)
    with pytest.raises(MemoryBackendError, match="search failed"):
        backend.recall("q")


def test_stats_delta_is_additive() -> None:
    backend = _backend(FakeClient())
    before = backend.stats()
    backend.ingest_rounds([_record(1)])
    backend.recall("q")
    delta = backend.stats_delta(before)
    assert delta["episodes"] == 1
    assert delta["search_calls"] == 2


# -- pinned MCP checkout ----------------------------------------------------------


def _fake_mcp_root(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    shas: dict[str, str] = {}
    for name in gb._MCP_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {name}\n", encoding="utf-8")
        shas[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return tmp_path, shas


def test_verify_mcp_root_accepts_matching_checkout(tmp_path) -> None:
    root, shas = _fake_mcp_root(tmp_path)
    raw = _raw()
    raw["mcp_server"]["root"] = str(root)
    raw["mcp_server"]["file_sha256"] = shas
    resolved = gb.validate_graphiti_config(
        raw, run_base_url=RUN_URL, run_model=RUN_MODEL
    )
    assert gb.verify_mcp_root(resolved) == root


def test_verify_mcp_root_rejects_changed_file_and_missing_root(tmp_path) -> None:
    root, shas = _fake_mcp_root(tmp_path)
    (root / "src/services/factories.py").write_text("changed\n", encoding="utf-8")
    raw = _raw()
    raw["mcp_server"]["root"] = str(root)
    raw["mcp_server"]["file_sha256"] = shas
    resolved = gb.validate_graphiti_config(
        raw, run_base_url=RUN_URL, run_model=RUN_MODEL
    )
    with pytest.raises(SessionActionError, match="differs from the pin"):
        gb.verify_mcp_root(resolved)
    raw["mcp_server"]["root"] = str(tmp_path / "missing")
    resolved = gb.validate_graphiti_config(
        raw, run_base_url=RUN_URL, run_model=RUN_MODEL
    )
    with pytest.raises(SessionActionError, match="GRAPHITI_MCP_ROOT"):
        gb.verify_mcp_root(resolved)


@pytest.mark.skipif(
    not os.environ.get("GRAPHITI_MCP_ROOT"),
    reason="needs the pinned graphiti mcp-v1.1.5 checkout (GRAPHITI_MCP_ROOT)",
)
def test_real_pinned_checkout_matches_shipped_pins() -> None:
    resolved = _resolved()
    gb.verify_mcp_root(resolved)


# -- runner -------------------------------------------------------------------------


def _trim_offline(config: dict) -> dict:
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    for arm in ("mem0", "ledgermind", "reme", "hindsight", "cognee"):
        config.pop(f"_{arm}_config", None)
        config[f"{arm}_file"] = None
        config[f"{arm}_file_sha256"] = ""
        config[f"{arm}_config_digest"] = ""
        config[arm] = {}
    config["ledgermind_shards"] = None
    config["reme_shards"] = None
    return config


def _offline_graphiti_config(tmp_path: Path, clients: dict[str, FakeClient]) -> dict:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["graphiti"]
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-graphiti.json")
    config["_graphiti_config"] = shipped["_graphiti_config"]
    config["graphiti"] = dict(shipped["graphiti"])
    config["graphiti_file_sha256"] = shipped["graphiti_file_sha256"]
    config["graphiti_config_digest"] = shipped["graphiti_config_digest"]
    meters: dict[str, FakeMeter] = {}

    def meter_factory(scenario_id: str) -> FakeMeter:
        meters[scenario_id] = FakeMeter()
        return meters[scenario_id]

    def client_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = FakeClient(meters.get(scenario_id))
        clients[scenario_id] = client
        return client

    config["_graphiti_meter_factory"] = meter_factory
    config["_graphiti_client_factory"] = client_factory
    runner.validate_config(config)
    return config


def test_runner_offline_full_run_with_fake_graphiti_client(tmp_path) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    jobs = runner.build_jobs(config)[0]
    planned = runner._graphiti_planned_episodes(jobs)
    assert planned > 0

    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["graphiti"]
    assert manifest["graphiti_file_sha256"] == config["graphiti_file_sha256"]
    assert block["render_deviation"] == gb.GRAPHITI_RENDER_DEVIATION
    assert block["graphiti_core"] == "0.32.0"
    assert block["mcp_server"]["version"] == "1.1.5"
    assert block["continuous"]["episodes_planned"] == planned

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    written = sum(len(c.episodes) for c in clients.values())
    assert extraction["episodes"] == written > 0
    assert extraction["metering_complete"] is True
    assert extraction["mcp_tool_calls"] == 0
    assert extraction["extraction_cost_usd"] == pytest.approx(written * COST_PER_EPISODE)
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert metrics["probes_total"] == len(probes) == 3
    assert all(row["status"] != "memory_error" for row in probes)
    assert all(client.closed for client in clients.values())
    costs = metrics["costs"]
    assert costs["memory_cost_status"] == "metered_proxy"
    assert costs["memory_cost_usd"] == pytest.approx(extraction["extraction_cost_usd"])


def test_runner_ingest_failure_poisons_only_its_family(tmp_path) -> None:
    clients: dict[str, FakeClient] = {}
    config = _offline_graphiti_config(tmp_path, clients)
    inner = config["_graphiti_client_factory"]

    def failing_factory(resolved, *, group_id: str, scenario_id: str) -> FakeClient:
        client = inner(resolved, group_id=group_id, scenario_id=scenario_id)
        client.fail_add = True
        return client

    config["_graphiti_client_factory"] = failing_factory
    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "graphiti"
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert probes and all(row["status"] == "memory_error" for row in probes)
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["memory_extraction"]["family_errors"]


def test_offline_graphiti_without_seam_is_rejected(tmp_path) -> None:
    config = _offline_graphiti_config(tmp_path, {})
    config.pop("_graphiti_client_factory")
    with pytest.raises(SessionActionError, match="graphiti arm requires live mode"):
        runner.validate_config(config)

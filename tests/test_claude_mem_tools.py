"""claude-mem agent-side search tools and Chroma (offline).

The probe agent of the ``claude_mem`` arm gets claude-mem's own read-only
MCP search tools; these tests drive the generic ``memory_tools`` seam of
``run_action_probe`` with a stub provider, the backend's MCP wiring with
a fake server, the Chroma index barrier on a real SQLite file and the
one-time Chroma prefetch with a fake runner. No node, uvx or network.
"""

from __future__ import annotations

import dataclasses
import json
import signal
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import claude_mem_backend as cm  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.mem0_oss_backend import MemoryBackendError  # noqa: E402
from harness.session_action_baselines import SessionActionError  # noqa: E402
from harness.session_action_providers import _structured_parameters  # noqa: E402
from tests.test_claude_mem_backend import (  # noqa: E402
    FakeMcp,
    FakeWorker,
    _backend,
    _resolved,
    _round,
)
from tests.test_hooks import decision, mini_parts  # noqa: E402

RECORD = decision("record_deployment_window", {"value": "2026-07-10"}, "c-rec")
FINISH = decision("finish", {"deployment_window": "2026-07-24"}, "c-fin")


class StubProvider:
    def __init__(self, decisions: list[dict[str, Any]]) -> None:
        self.decisions = list(decisions)
        self.records: list[dict[str, Any]] = []
        self.contracts: list[dict[str, Any]] = []
        self.wires: list[list[dict[str, Any]]] = []

    def act(self, wire, task_id=None, step=None, output_contract=None):  # noqa: ANN001
        self.contracts.append(output_contract)
        self.wires.append(wire)
        self.records.append({"step": step})
        return self.decisions.pop(0)


class StubTools:
    def __init__(self, max_calls: int = 2) -> None:
        self.definitions = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Smart search",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]
        self.names = frozenset({"search"})
        self.max_calls = max_calls
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.limit_hits = 0

    def call(self, name: str, arguments: dict[str, str]) -> tuple[str, bool]:
        self.calls.append((name, dict(arguments)))
        return f"#1 deployment window 2026-07-24 ({arguments.get('query')})", False

    def note_limit_hit(self) -> None:
        self.limit_hits += 1


def _probe(decisions, *, tools=None, max_actions: int = 3):
    parts = mini_parts()
    provider = StubProvider(decisions)
    result = sab.run_action_probe(
        task=parts["task"],
        rubric=parts["rubric"],
        memory=sab.NoMemoryBackend().recall("query"),
        provider=provider,
        arm="claude_mem",
        language="en",
        max_actions=max_actions,
        memory_tools=tools,
    )
    return result, provider, parts


def _search(tid: str, query: str = "deployment") -> dict[str, Any]:
    return decision("search", {"query": query}, tid)


# -- probe loop -----------------------------------------------------------------


def test_without_memory_tools_the_probe_is_unchanged() -> None:
    result, provider, parts = _probe([RECORD, FINISH])
    trace = result["trace"]
    assert "memory_tool_calls" not in trace
    assert all("memory_tool_turn" not in row for row in trace["agent_prompts"])
    catalog = sab.action_catalog(parts["task"])
    assert provider.contracts[0] == sab.output_contract(catalog)


def _manifest_for(parts, tool_definitions_by_probe=None) -> dict[str, Any]:
    task = parts["task"]
    return sab.build_manifest(
        config={"arms": ["claude_mem"], "mode": "offline", "language": "en"},
        tasks={"P1": task},
        rubrics={"P1": parts["rubric"]},
        prompts={"P1": sab.build_agent_system_prompt(task, language="en")},
        catalogs={"P1": sab.action_catalog(task)},
        source_hashes={"sessions": "s", "rubric": "r"},
        derived=True,
        tool_definitions_by_probe=tool_definitions_by_probe,
    )


def test_manifest_contract_includes_memory_tools_the_probe_saw() -> None:
    parts = mini_parts()
    catalog = sab.action_catalog(parts["task"])
    definitions = StubTools().definitions
    manifest = _manifest_for(parts, {"P1": definitions})
    contract = manifest["output_contracts_by_probe"]["P1"]
    # Descriptor-for-descriptor the contract the provider was handed,
    # demand digest included (the review finding: it used to record
    # the tool-less contract, so the digest diverged from the calls).
    assert contract == sab.output_contract(catalog, definitions)
    names = [t["function"]["name"] for t in contract["tools"]]
    assert names[-2:] == ["search", "finish"]


def test_manifest_contract_without_memory_tools_stays_legacy() -> None:
    parts = mini_parts()
    catalog = sab.action_catalog(parts["task"])
    manifest = _manifest_for(parts)
    contract = manifest["output_contracts_by_probe"]["P1"]
    assert contract == sab.output_contract(catalog)
    assert "search" not in [t["function"]["name"] for t in contract["tools"]]
    # A probe that never got tools in a mixed run keeps the legacy
    # byte-identical contract too.
    mixed = _manifest_for(parts, {"OTHER": StubTools().definitions})
    assert mixed["output_contracts_by_probe"]["P1"] == contract


def test_memory_tool_calls_do_not_use_task_actions() -> None:
    tools = StubTools(max_calls=2)
    result, provider, _parts = _probe(
        [_search("s1"), _search("s2", "window"), RECORD, FINISH],
        tools=tools,
        max_actions=2,
    )
    trace = result["trace"]
    assert trace["termination_reason"] == "model_finish"
    assert trace["action_count"] == 2  # record + finish, the searches are extra
    assert trace["memory_tool_call_count"] == 2
    assert [c["tool"] for c in trace["memory_tool_calls"]] == ["search", "search"]
    assert [c["step"] for c in trace["memory_tool_calls"]] == [1, 1]
    assert trace["memory_tool_result_tokens"] > 0
    assert tools.calls == [
        ("search", {"query": "deployment"}),
        ("search", {"query": "window"}),
    ]
    # Agent calls: 2 search turns + 2 task actions, all in the call slice.
    assert len(result["calls"]) == 4
    assert [p.get("memory_tool_turn") for p in trace["agent_prompts"]] == [0, 1, 2, 0]
    # The search tool sits before finish in the agent's tool list.
    names = [t["function"]["name"] for t in provider.contracts[0]["tools"]]
    assert names[-2:] == ["search", "finish"]
    # The agent sees the product's own result text as the tool answer.
    tool_msgs = [m for m in trace["conversation"] if m["role"] == "tool"]
    assert tool_msgs[0]["content"].startswith("#1 deployment window 2026-07-24")
    assert "remaining_memory_tool_calls: 1" in tool_msgs[0]["content"]
    assert "remaining_actions: 2" in tool_msgs[0]["content"]


def test_memory_tool_calls_past_the_cap_are_invalid_task_actions() -> None:
    tools = StubTools(max_calls=1)
    result, _provider, _parts = _probe(
        [_search("s1"), _search("s2"), RECORD, FINISH], tools=tools, max_actions=3
    )
    trace = result["trace"]
    assert trace["memory_tool_call_count"] == 1
    assert len(tools.calls) == 1
    assert tools.limit_hits == 1
    first = trace["steps"][0]
    assert first["decision"]["action"] == "search"
    assert first["accepted"] is False
    assert first["diagnostic_code"] == "memory_tool_limit"
    assert trace["invalid_action_count"] == 1
    assert trace["action_count"] == 3


def test_extra_tools_must_not_clash_with_the_catalogue() -> None:
    parts = mini_parts()
    catalog = sab.action_catalog(parts["task"])
    clash = [{"type": "function", "function": {"name": "finish", "parameters": {}}}]
    with pytest.raises(SessionActionError, match="clashes"):
        sab.output_contract(catalog, clash)


def test_provider_passes_arrays_only_for_tools_that_declare_them() -> None:
    contract = {
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_observations",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "ids": {"type": "array"},
                            "orderBy": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "finish",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            },
        ]
    }
    assert _structured_parameters(contract, "get_observations") == frozenset({"ids"})
    assert _structured_parameters(contract, "finish") == frozenset()
    assert _structured_parameters(None, "finish") == frozenset()


# -- backend MCP wiring ---------------------------------------------------------


def test_probe_tools_offers_only_the_configured_read_only_tools(tmp_path) -> None:
    mcp = FakeMcp()
    backend, _worker = _backend(tmp_path, mcp=mcp)
    tools = backend.probe_tools()
    names = [d["function"]["name"] for d in tools.definitions]
    assert names == list(backend.config.mcp_tools)
    assert "save_memory" not in tools.names
    get_obs = next(
        d for d in tools.definitions if d["function"]["name"] == "get_observations"
    )
    assert "$schema" not in get_obs["function"]["parameters"]
    assert get_obs["function"]["description"] == "Step 3"
    assert tools.max_calls == backend.config.mcp_max_calls_per_probe
    assert backend.probe_tools() is tools  # one server per family


def test_probe_tools_refuses_a_missing_or_writable_tool(tmp_path) -> None:
    writable = dataclasses.replace(_resolved(), mcp_tools=("search", "save_memory"))
    backend, _ = _backend(tmp_path / "a", mcp=FakeMcp(), resolved=writable)
    with pytest.raises(MemoryBackendError, match="not marked read-only"):
        backend.probe_tools()
    missing = dataclasses.replace(_resolved(), mcp_tools=("search", "nope"))
    backend, _ = _backend(tmp_path / "b", mcp=FakeMcp(), resolved=missing)
    with pytest.raises(MemoryBackendError, match="does not offer tool 'nope'"):
        backend.probe_tools()


def test_tool_calls_get_schema_types_and_are_counted(tmp_path) -> None:
    mcp = FakeMcp()
    backend, _ = _backend(tmp_path, mcp=mcp)
    tools = backend.probe_tools()
    text, error = tools.call("get_observations", {"ids": "[3, 4]"})
    assert error is False and "get_observations result" in text
    tools.call("get_observations", {"ids": "5"})
    tools.call("search", {"query": "auth", "limit": "5"})
    _text, error = tools.call("get_observations", {"ids": "[]"})
    assert error is True
    assert mcp.calls[:3] == [
        ("get_observations", {"ids": [3, 4]}),
        ("get_observations", {"ids": [5]}),
        ("search", {"query": "auth", "limit": 5.0}),
    ]
    stats = backend.stats()
    assert stats["mcp_tool_calls"] == 4
    assert stats["mcp_tool_errors"] == 1
    tools.note_limit_hit()
    assert backend.stats()["mcp_tool_limit_hits"] == 1


def test_mcp_transport_failure_is_memory_backend_error(tmp_path) -> None:
    mcp = FakeMcp()
    backend, _ = _backend(tmp_path, mcp=mcp)
    tools = backend.probe_tools()
    mcp.fail = True
    with pytest.raises(MemoryBackendError, match="MCP search failed"):
        tools.call("search", {"query": "x"})


def test_close_closes_the_mcp_server(tmp_path) -> None:
    mcp = FakeMcp()
    backend, worker = _backend(tmp_path, mcp=mcp)
    backend.probe_tools()
    backend.close()
    assert mcp.closed and worker.stopped


@pytest.mark.parametrize(
    "value, schema, expected",
    [
        ("7", {"type": "integer"}, 7),
        ("7.5", {"type": "number"}, 7.5),
        ("true", {"type": "boolean"}, True),
        ("[1, 2]", {"type": "array", "items": {"type": "number"}}, [1, 2]),
        ("1,2", {"type": "array", "items": {"type": "integer"}}, [1, 2]),
        ('{"a": 1}', {"type": "object"}, {"a": 1}),
        ("auth", {"type": "string"}, "auth"),
        ("x", {"type": ["number", "null"]}, "x"),
    ],
)
def test_coerce_argument(value, schema, expected) -> None:
    assert cm._coerce_argument(value, schema) == expected


# -- Chroma ---------------------------------------------------------------------


def _chroma_db(
    data_dir: Path, *, observations: int, summaries: int, prompts: int
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(data_dir / "claude-mem.db")
    conn.executescript(
        """
        CREATE TABLE observations (id INTEGER PRIMARY KEY, project TEXT);
        CREATE TABLE session_summaries (id INTEGER PRIMARY KEY, project TEXT);
        CREATE TABLE sdk_sessions (id INTEGER PRIMARY KEY, project TEXT);
        CREATE TABLE user_prompts (id INTEGER PRIMARY KEY, session_db_id INTEGER);
        CREATE TABLE pending_messages (id INTEGER PRIMARY KEY);
        INSERT INTO sdk_sessions VALUES (1, 'workspace');
        """
    )
    for i in range(1, observations + 1):
        conn.execute("INSERT INTO observations VALUES (?, 'workspace')", (i,))
    for i in range(1, summaries + 1):
        conn.execute("INSERT INTO session_summaries VALUES (?, 'workspace')", (i,))
    for i in range(1, prompts + 1):
        conn.execute("INSERT INTO user_prompts VALUES (?, 1)", (i,))
    conn.commit()
    conn.close()


def _sync_state(data_dir: Path, marks: dict[str, Any]) -> None:
    (data_dir / "chroma-sync-state.json").write_text(json.dumps({"workspace": marks}))


def test_chroma_lag_follows_the_products_watermarks(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    _chroma_db(backend.data_dir, observations=5, summaries=3, prompts=3)
    assert backend._chroma_lag() == 11  # no state yet: everything is behind
    _sync_state(
        backend.data_dir,
        {
            "observations": 5,
            "summaries": 2,
            "prompts": 3,
            "pending": {"summaries": [3]},
        },
    )
    assert backend._chroma_lag() == 1
    _sync_state(
        backend.data_dir,
        {
            "observations": 5,
            "summaries": 3,
            "prompts": 3,
            "fragmentReconciliation": {"summaries": [2]},
        },
    )
    assert backend._chroma_lag() == 1
    _sync_state(backend.data_dir, {"observations": 5, "summaries": 3, "prompts": 3})
    assert backend._chroma_lag() == 0
    _sync_state(
        backend.data_dir,
        {"observations": 5, "summaries": 3, "prompts": 3, "rebuildPending": True},
    )
    assert backend._chroma_lag() == 11


def test_chroma_lag_is_busy_when_a_table_kind_is_unreadable(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    # A valid SQLite file with none of the expected tables: every
    # per-kind query errors. Fail closed (busy), never drained.
    backend.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(backend.data_dir / "claude-mem.db")
    conn.close()
    assert backend._chroma_lag() == 1
    assert backend._idle_now() is False


def test_recall_read_only_audit_counts_sdk_sessions(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    _chroma_db(backend.data_dir, observations=1, summaries=0, prompts=0)
    memory = backend.recall("q")
    assert memory.diagnostics["read_only"] is True
    assert memory.diagnostics["db_counts"]["sdk_sessions"] == 1


def test_recall_without_a_db_is_not_reported_read_only(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    memory = backend.recall("q")
    assert memory.diagnostics["read_only"] is False


def test_barrier_waits_for_chroma_to_index_every_row(tmp_path) -> None:
    worker = FakeWorker(None)
    backend, _ = _backend(tmp_path, worker=worker)
    _chroma_db(backend.data_dir, observations=2, summaries=1, prompts=1)
    _sync_state(backend.data_dir, {"observations": 1, "summaries": 1, "prompts": 1})
    polls = {"n": 0}

    def sleep(_s: float) -> None:
        polls["n"] += 1
        if polls["n"] == 4:
            _sync_state(
                backend.data_dir, {"observations": 2, "summaries": 1, "prompts": 1}
            )

    backend._sleep = sleep
    backend.ingest_rounds([_round("r1", n=0)])
    assert polls["n"] >= 4
    assert backend.stats()["chroma_waits"] >= 3


def test_chroma_off_skips_the_index_barrier_and_cache(tmp_path) -> None:
    off = dataclasses.replace(
        _resolved(), settings={"CLAUDE_MEM_CHROMA_ENABLED": "false"}
    )
    backend, _ = _backend(tmp_path, resolved=off)
    _chroma_db(backend.data_dir, observations=2, summaries=0, prompts=0)
    assert off.chroma_enabled is False
    backend.ingest_rounds([_round("r1", n=0)])
    assert backend.stats()["chroma_waits"] == 0
    assert "UV_CACHE_DIR" not in backend.env()
    assert not (backend.home / ".cache" / "chroma").exists()
    assert cm.prefetch_chroma(off) == {"chroma_enabled": False}


def _plugin_with_worker(tmp_path: Path, text: str) -> Path:
    root = tmp_path / "plugin"
    (root / "scripts").mkdir(parents=True)
    (root / "scripts" / "worker-service.cjs").write_text(text)
    return root


def test_prefetch_downloads_once_into_the_shared_cache(tmp_path, monkeypatch) -> None:
    bundle = (
        " ".join(
            p
            for p in cm.CHROMA_UVX_PINS
            if not p.startswith("--") and "chroma-mcp" not in p
        )
        + ' "chroma-mcp" _X="0.2.6"'
    )  # the bundle builds name + "==" + version
    root = _plugin_with_worker(tmp_path, f"spawn uvx {bundle}")
    uvx = tmp_path / "bin" / "uvx"
    uvx.parent.mkdir()
    uvx.write_text("#!/bin/sh\n")
    uvx.chmod(0o755)
    resolved = dataclasses.replace(
        _resolved(),
        plugin_root=str(root),
        cache_dir=str(tmp_path / "cache"),
        uvx=str(uvx),
    )
    seen: list[dict[str, Any]] = []

    def runner(argv, stdin_text, *, timeout, cwd, env):  # noqa: ANN001
        seen.append({"argv": argv, "env": env})
        cm.chroma_cache_paths(resolved)["model"].mkdir(parents=True)
        (cm.chroma_cache_paths(resolved)["model"] / "model.onnx").write_text("m")
        return 0, "", ""

    first = cm.prefetch_chroma(resolved, runner=runner)
    assert first["prefetched"] is True
    argv = seen[0]["argv"]
    assert argv[0] == str(uvx.resolve())
    assert argv[1 : 1 + len(cm.CHROMA_UVX_PINS)] == list(cm.CHROMA_UVX_PINS)
    assert seen[0]["env"]["HOME"] == str(tmp_path / "cache" / "home")
    assert seen[0]["env"]["UV_CACHE_DIR"] == str(tmp_path / "cache" / "uv")
    assert cm.prefetch_chroma(resolved, runner=runner)["prefetched"] is False
    assert len(seen) == 1


def _prefetch_resolved(tmp_path: Path) -> cm.ResolvedClaudeMemConfig:
    bundle = (
        " ".join(
            p
            for p in cm.CHROMA_UVX_PINS
            if not p.startswith("--") and "chroma-mcp" not in p
        )
        + ' "chroma-mcp" _X="0.2.6"'
    )
    root = _plugin_with_worker(tmp_path, f"spawn uvx {bundle}")
    uvx = tmp_path / "bin" / "uvx"
    uvx.parent.mkdir(exist_ok=True)
    uvx.write_text("#!/bin/sh\n")
    uvx.chmod(0o755)
    return dataclasses.replace(
        _resolved(),
        plugin_root=str(root),
        cache_dir=str(tmp_path / "cache"),
        uvx=str(uvx),
    )


def _marker(resolved) -> Path:  # noqa: ANN001
    return cm.chroma_cache_paths(resolved)["root"] / ".memroi-chroma-prefetch-complete"


def test_prefetch_reruns_when_only_a_partial_model_dir_exists(tmp_path) -> None:
    resolved = _prefetch_resolved(tmp_path)
    model = cm.chroma_cache_paths(resolved)["model"]
    model.mkdir(parents=True)
    (model / "partial.bin").write_text("interrupted download debris")
    calls: list[Any] = []

    def runner(argv, stdin_text, *, timeout, cwd, env):  # noqa: ANN001
        calls.append(argv)
        (model / "model.onnx").write_text("m")
        return 0, "", ""

    assert cm.prefetch_chroma(resolved, runner=runner)["prefetched"] is True
    assert len(calls) == 1
    assert _marker(resolved).is_file()
    assert cm.prefetch_chroma(resolved, runner=runner)["prefetched"] is False
    assert len(calls) == 1


def test_prefetch_failure_writes_no_completion_marker(tmp_path) -> None:
    resolved = _prefetch_resolved(tmp_path)
    with pytest.raises(SessionActionError, match="Chroma prefetch failed"):
        cm.prefetch_chroma(resolved, runner=lambda *a, **k: (1, "", "boom"))
    assert not _marker(resolved).exists()


def test_prefetch_refuses_pins_the_worker_does_not_use(tmp_path) -> None:
    root = _plugin_with_worker(tmp_path, "spawn uvx chromadb==9.9.9")
    resolved = dataclasses.replace(
        _resolved(), plugin_root=str(root), cache_dir=str(tmp_path / "cache")
    )
    with pytest.raises(SessionActionError, match="not in the pinned worker bundle"):
        cm.prefetch_chroma(resolved, runner=lambda *a, **k: (0, "", ""))


def test_stray_chroma_processes_are_found_by_their_data_dir(tmp_path) -> None:
    marker = str(tmp_path / "data" / "chroma")
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)", "--data-dir", marker]
    )
    try:
        assert proc.pid in cm._stray_pids(marker)
        assert proc.pid not in cm._stray_pids(str(tmp_path / "other"))
    finally:
        proc.kill()
        proc.wait()


def test_reap_strays_kills_processes_that_ignore_sigterm(tmp_path) -> None:
    backend, _ = _backend(tmp_path)
    marker = str(backend.data_dir / "chroma")
    code = (
        "import signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "time.sleep(30)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code, "--data-dir", marker])
    try:
        assert proc.pid in cm._stray_pids(marker)
        backend._reap_strays()
        assert proc.wait(timeout=10) == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

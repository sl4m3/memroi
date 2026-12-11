"""claude-mem Chroma and the active-memory-only probe (offline).

memroi measures active memory only: the ``claude_mem`` probe agent gets
no MCP tools, like every other arm. These tests check that the probe
loop has no memory-tools seam, the Chroma index barrier on a real SQLite
file and the one-time Chroma prefetch with a fake runner. No node, uvx
or network.
"""

from __future__ import annotations

import dataclasses
import inspect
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
from harness.session_action_baselines import SessionActionError  # noqa: E402
from harness.session_action_providers import _structured_parameters  # noqa: E402
from tests.test_claude_mem_backend import (  # noqa: E402
    FakeWorker,
    _backend,
    _resolved,
    _round,
)


# -- active memory only -----------------------------------------------------------


def test_probe_loop_offers_no_memory_tools() -> None:
    params = inspect.signature(sab.run_action_probe).parameters
    assert "memory_tools" not in params
    assert list(inspect.signature(sab.output_contract).parameters) == ["catalog"]


def test_claude_mem_backend_has_no_agent_side_tools() -> None:
    assert not hasattr(cm.ClaudeMemBackend, "probe_tools")
    assert not hasattr(cm, "McpStdioClient")
    assert "no MCP tools" in cm.CLAUDE_MEM_RENDER_DEVIATION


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
    # The child reports once SIGTERM is ignored; reaping before that
    # would race the handler and end the child with SIGTERM.
    code = (
        "import signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "sys.stdout.write('ready\\n'); sys.stdout.flush(); "
        "time.sleep(30)"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, "--data-dir", marker],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "ready"
        assert proc.pid in cm._stray_pids(marker)
        backend._reap_strays()
        assert proc.wait(timeout=10) == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

"""Deterministic offline tests for the ``mnemocore`` memory arm."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from harness import mnemocore_backend
from harness.claude_mem_backend import McpStdioClient
from harness.mem0_oss_backend import MemoryBackendError
from harness.mnemocore_backend import (
    MNEMOCORE_MAX_CONTENT_CHARS,
    MNEMOCORE_PIN,
    MnemoCoreBackend,
    _format_iso_utc,
    _render_message,
    _verify_pinned_mnemocore,
    validate_mnemocore_config,
)
from harness.run_summary import arm_row
from harness.session_action_baselines import (
    SessionActionError,
    aggregate_metrics,
    build_manifest,
    verify_action_bundle,
)
from tools import run_session_baselines as runner


def _raw_config(work_dir: Path, **overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "work_dir": str(work_dir),
        "tenant_id": "local",
        "user_id": "default",
        "agent_id": "default",
        "language": "default",
        "admission_mode": "off",
        "max_record_chars": MNEMOCORE_MAX_CONTENT_CHARS,
        "limits": {
            "max_rounds_per_family": 20,
            "max_rounds_per_run": 100,
            "max_records_per_family": 200,
            "max_records_per_run": 1000,
        },
    }
    cfg.update(overrides)
    return cfg


class _FakeStore:
    def __init__(self, *, fail_on: int | None = None) -> None:
        self.records: list[tuple[str, dict[str, Any]]] = []
        self.closed = False
        self._fail_on = fail_on

    def remember(self, content: str, **kwargs: Any) -> dict[str, Any]:
        if self._fail_on is not None and len(self.records) >= self._fail_on:
            raise RuntimeError("boom write")
        self.records.append((content, dict(kwargs)))
        return {"id": f"mem-{len(self.records)}"}

    def close(self) -> None:
        self.closed = True


class _FakeMCP:
    def __init__(self, store: _FakeStore, *, fail_tool: bool = False) -> None:
        self._store = store
        self._fail_tool = fail_tool
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "memory_search",
                "description": "Search stored memories",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "memory_history",
                "description": "Show revision history",
                "inputSchema": {
                    "type": "object",
                    "properties": {"memory_id": {"type": "string"}},
                    "required": ["memory_id"],
                },
            },
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        if self._fail_tool:
            raise RuntimeError("tool boom")
        return {
            "tool": name,
            "count": len(self._store.records),
            "results": [
                {"id": f"mem-{i + 1}", "content": c}
                for i, (c, _) in enumerate(self._store.records)
            ],
        }

    def render_compact(self, name: str, payload: dict[str, Any]) -> str:
        return f"<<<{name}>>>\n{payload['count']} stored\n<<<END>>>"

    def close(self) -> None:
        self.closed = True


def test_validate_mnemocore_config_strict(tmp_path: Path) -> None:
    resolved = validate_mnemocore_config(_raw_config(tmp_path))
    redacted = resolved.redacted_dict()
    assert redacted["pin"] == MNEMOCORE_PIN
    assert redacted["work_dir"] == "<work_dir>"
    assert redacted["embedder"] is None
    assert redacted["decay"] == "kind_aware"
    assert redacted["time_zone"] == "UTC"

    with pytest.raises(SessionActionError, match="unknown keys"):
        validate_mnemocore_config(_raw_config(tmp_path, extra_key=1))
    with pytest.raises(SessionActionError, match="schema_version"):
        validate_mnemocore_config(_raw_config(tmp_path, schema_version=2))
    with pytest.raises(SessionActionError, match="language"):
        validate_mnemocore_config(_raw_config(tmp_path, language="klingon"))
    with pytest.raises(SessionActionError, match="admission_mode"):
        validate_mnemocore_config(_raw_config(tmp_path, admission_mode="invalid"))
    with pytest.raises(SessionActionError, match="max_record_chars"):
        validate_mnemocore_config(
            _raw_config(tmp_path, max_record_chars=MNEMOCORE_MAX_CONTENT_CHARS + 1)
        )
    with pytest.raises(SessionActionError, match="tenant_id"):
        validate_mnemocore_config(_raw_config(tmp_path, tenant_id="../evil"))


def test_backend_ingest_timestamps_dedup_and_readonly_tools(tmp_path: Path) -> None:
    cfg = validate_mnemocore_config(_raw_config(tmp_path, max_record_chars=40))
    stores: dict[str, _FakeStore] = {}
    mcps: list[_FakeMCP] = []

    def store_factory(db_path: Path, _cfg: Any, scenario_id: str) -> _FakeStore:
        assert db_path.is_relative_to(tmp_path.resolve())
        st = _FakeStore()
        stores[scenario_id] = st
        return st

    def mcp_factory(_db_path: Path, _cfg: Any, scenario_id: str) -> _FakeMCP:
        m = _FakeMCP(stores[scenario_id])
        mcps.append(m)
        return m

    backend = MnemoCoreBackend(
        cfg,
        scenario_id="atlas",
        budget_tokens=None,
        run_token="t1",
        store_factory=store_factory,
        mcp_factory=mcp_factory,
    )
    backend.prepare()

    segments = [
        {
            "round_id": "r1",
            "part": "full",
            "ordinal": 0,
            "messages": [
                {
                    "role": "user",
                    "content": "Atlas staging uses port 8080 and this message is long enough to split.",
                    "timestamp": 1764583200.0,
                },
                {
                    "role": "tool",
                    "tool_call_id": "tc1",
                    "content": "ok",
                },
            ],
        }
    ]
    delta = backend.ingest_rounds(segments)
    assert delta["rounds"] == 1
    assert delta["messages"] == 2
    assert delta["dialogue_turns"] == 1
    assert delta["tool_events"] == 1
    assert delta["real_timestamps"] == 1
    assert delta["logical_reference_times"] == 1
    assert delta["records_written"] >= 3
    assert stores["atlas"].records[0][1]["observed_at"].endswith("Z")
    assert "observed_at" not in stores["atlas"].records[-1][1]

    # Duplicate round rejected.
    with pytest.raises(MemoryBackendError, match="duplicate"):
        backend.ingest_rounds(segments)

    # recall() is strictly empty/non-injecting (no synthetic hook).
    ctx = backend.recall("port")
    assert ctx.empty is True
    assert ctx.diagnostics["mode"] == "read_only_mcp_tools"

    # probe_tools() exposes read-only tools and never writes.
    records_before = len(stores["atlas"].records)
    tools = backend.probe_tools()
    assert tools.names == frozenset({"memory_search", "memory_history"})
    text, is_err = tools.call("memory_search", {"query": "Atlas", "limit": "5"})
    assert is_err is False
    assert f"{records_before} stored" in text
    assert mcps[-1].calls == [("memory_search", {"query": "Atlas", "limit": 5})]
    assert len(stores["atlas"].records) == records_before
    assert backend.stats()["tool_calls"] == 1
    assert backend.stats()["tool_result_tokens"] > 0

    backend.close()
    assert stores["atlas"].closed is True
    assert mcps[-1].closed is True
    # KEEP_STORE_DEFAULT='always' preserves the family directory.
    assert backend.db_path.parent.exists()


def test_backend_caps_and_tool_error_containment(tmp_path: Path) -> None:
    cfg = validate_mnemocore_config(
        _raw_config(
            tmp_path,
            limits={
                "max_rounds_per_family": 1,
                "max_rounds_per_run": 10,
                "max_records_per_family": 10,
                "max_records_per_run": 10,
            },
        )
    )
    st = _FakeStore()
    backend = MnemoCoreBackend(
        cfg,
        scenario_id="cap",
        run_token="r1",
        store_factory=lambda *_: st,
        mcp_factory=lambda *_: _FakeMCP(st, fail_tool=True),
    )
    backend.prepare()
    backend.ingest_rounds(
        [{"round_id": "r1", "messages": [{"role": "user", "content": "hi"}]}]
    )
    with pytest.raises(MemoryBackendError, match="max_rounds_per_family"):
        backend.ingest_rounds(
            [{"round_id": "r2", "messages": [{"role": "user", "content": "hi2"}]}]
        )
    tools = backend.probe_tools()
    msg, is_err = tools.call("memory_search", {"query": "hi"})
    assert is_err is True
    assert "tool boom" in msg
    assert backend.stats()["tool_errors"] == 1
    backend.close()


def test_zero_llm_aggregate_metrics_and_run_summary_complete(tmp_path: Path) -> None:
    cfg = validate_mnemocore_config(_raw_config(tmp_path))
    config: dict[str, Any] = {
        "schema_version": 1,
        "provider": "mock",
        "model": "mock-model",
        "mode": "offline",
        "arms": ["mnemocore"],
        "language": "en",
        "max_actions": 12,
        "top_k": 8,
        "context_budget_tokens": 1000000,
        "memory_injection_budget_tokens": 4096,
        "mnemocore_file": "configs/mnemocore.json",
        "mnemocore_file_sha256": "a" * 64,
        "mnemocore_config_digest": "b" * 64,
        "mnemocore_version": MNEMOCORE_PIN,
        "mnemocore": {"pin": MNEMOCORE_PIN, "deviations": ["d"]},
        "_mnemocore_config": cfg,
    }
    manifest = build_manifest(
        config=config,
        tasks={},
        rubrics={},
        prompts={},
        catalogs={},
        source_hashes={"corpus": "0" * 64, "sessions": "1" * 64, "rubric": "2" * 64},
        derived=False,
        arm="mnemocore",
    )
    assert manifest["mnemocore_file_sha256"] == "a" * 64
    assert manifest["mnemocore_version"] == MNEMOCORE_PIN

    stats = runner._aggregate_memory_stats(
        config,
        [
            {
                "probe_id": "p1",
                "scenario_id": "s1",
                "rounds": 1,
                "messages": 2,
                "records_written": 2,
                "tool_calls": 1,
            }
        ],
        arm="mnemocore",
    )
    assert stats is not None
    metrics = aggregate_metrics(
        arm="mnemocore",
        traces=[
            {
                "probe_id": "p1",
                "arm": "mnemocore",
                "status": "ok",
                "broken": False,
                "evaluation": {
                    "success": True,
                    "correct_field_count": 1,
                    "field_count": 1,
                    "field_statuses": {"f1": "correct"},
                    "incorrect_fields": [],
                    "forbidden_current_fields": [],
                },
                "termination_reason": "submit",
                "steps": [],
                "action_count": 1,
                "invalid_action_count": 0,
                "repeat_count": 0,
                "memory_injection_tokens": 0,
                "memory_injected_item_count": 0,
                "memory_injection_omitted_count": 0,
                "context_overflow_count": 0,
                "memory_tool_call_count": 1,
                "memory_tool_result_tokens": 25,
                "usage": {"input_tokens": 100, "output_tokens": 10, "cached_tokens": 0},
                "cost_usd": 0.01,
                "cost_agent_usd": 0.01,
                "cost_judge_usd": 0.0,
                "latency_s": 0.1,
            }
        ],
        mode="offline",
        calls=[],
        cost_usd=0.01,
        memory_stats=stats,
    )
    assert metrics["costs"]["memory_cost_status"] == "not_applicable"
    assert "memory_cost_usd" not in metrics["costs"]

    row = arm_row(metrics, bundle_dir=tmp_path)
    assert row["memory_cost_status"] == "not_applicable", row
    assert row["cost_complete"] is True, row
    assert row["memory_cache_cost"]["complete"] is True

    # Real tamper test lives in test_runner_end_to_end_offline_on_mini.


def test_runner_end_to_end_offline_on_mini(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    shipped = runner.load_config(root / "configs" / "scenarios" / "all-mnemocore.json")
    assert shipped["arms"] == ["mnemocore"]
    assert shipped["mnemocore_version"] == MNEMOCORE_PIN
    assert shipped["mnemocore_file_sha256"]

    sidecar = tmp_path / "mnemocore.json"
    sidecar.write_text(json.dumps(_raw_config(tmp_path / "stores")), encoding="utf-8")
    scenario = tmp_path / "scenario.json"
    scenario.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "mini-mnemocore-offline",
                "out_dir": str(tmp_path / "out"),
                "corpus": str(root / "examples/mini-15-rounds/corpus.json"),
                "sessions": str(root / "examples/mini-15-rounds/sessions.json"),
                "rubric": str(root / "examples/mini-15-rounds/rubric.json"),
                "mode": "offline",
                "provider": "recording_mock",
                "arms": ["no_memory"],
                "language": "en",
                "max_actions": 4,
                "context_budget_tokens": 100000,
                "memory_injection_budget_tokens": 4096,
                "top_k": 8,
                "budget_cap_usd": 1.0,
                "workers": 2,
                "mnemocore_file": str(sidecar),
            }
        ),
        encoding="utf-8",
    )
    cfg = runner.load_config(scenario)
    cfg["arms"] = ["mnemocore"]
    stores: dict[str, _FakeStore] = {}
    cfg["_mnemocore_store_factory"] = lambda _db, _c, sid: stores.setdefault(
        sid, _FakeStore()
    )
    cfg["_mnemocore_mcp_factory"] = lambda _db, _c, sid: _FakeMCP(stores[sid])

    result = runner.run(cfg)
    assert len(result["arms"]) == 1
    arm_entry = result["arms"][0]
    assert arm_entry["arm"] == "mnemocore"
    assert arm_entry["verification"]["ok"] is True, arm_entry["verification"]
    bundle_dir = Path(arm_entry["bundle"])
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    assert manifest["mnemocore_version"] == MNEMOCORE_PIN
    assert metrics["costs"]["memory_cost_status"] == "not_applicable"
    assert "memory_cost_usd" not in metrics["costs"]
    assert metrics["memory_extraction"]["records_written"] > 0
    assert manifest["output_contracts_by_probe"]
    assert all(st.closed for st in stores.values())
    row = arm_row(metrics, bundle_dir=bundle_dir)
    assert row["cost_complete"] is True, row
    assert row["memory_cache_cost"]["complete"] is True, row

    # Tamper checks on the real verified bundle.
    bad_manifest = dict(manifest, mnemocore_file_sha256="not-hex")
    (bundle_dir / "manifest.json").write_text(
        json.dumps(bad_manifest), encoding="utf-8"
    )
    bad_check = verify_action_bundle(bundle_dir)
    assert bad_check["ok"] is False
    assert any("mnemocore_file_sha256" in e for e in bad_check["errors"])

    for label, override, expected_err in (
        ("empty config digest", {"mnemocore_config_digest": ""}, "mnemocore_config_digest"),
        (
            "non-hex config digest",
            {"mnemocore_config_digest": "sha256:not-hex"},
            "mnemocore_config_digest",
        ),
        ("non-string version", {"mnemocore_version": 123}, "mnemocore_version"),
        ("non-mapping block", {"mnemocore": []}, "manifest mnemocore"),
    ):
        tampered = dict(manifest, **override)
        (bundle_dir / "manifest.json").write_text(
            json.dumps(tampered), encoding="utf-8"
        )
        check = verify_action_bundle(bundle_dir)
        assert check["ok"] is False, label
        assert any(expected_err in e for e in check["errors"]), (label, check["errors"])


def test_render_message_tool_calls_and_invalid_timestamps() -> None:
    text, is_dialogue, ts = _render_message(
        {
            "role": "assistant",
            "content": "",
            "timestamp": 1e20,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "a.py", "line": 3}',
                    },
                }
            ],
        }
    )
    assert text == 'tool_call[call_1] read_file: {"line": 3, "path": "a.py"}'
    assert is_dialogue is False
    assert ts is None

    text2, is_dialogue2, ts2 = _render_message(
        {
            "role": "assistant",
            "content": "Checking config.",
            "timestamp": 1764583200.0,
            "tool_calls": [
                {
                    "id": "call_2",
                    "name": "grep",
                    "arguments": {"pattern": "port"},
                }
            ],
        }
    )
    assert text2 == (
        "assistant: Checking config.\n"
        'tool_call[call_2] grep: {"pattern": "port"}'
    )
    assert is_dialogue2 is True
    assert ts2 == "2025-12-01T10:00:00Z"
    assert _format_iso_utc(1e20) is None
    assert _format_iso_utc(float("nan")) is None
    assert _format_iso_utc(True) is None


def test_offline_ingest_never_imports_mnemocore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for mod_name in list(sys.modules):
        if mod_name == "mnemocore" or mod_name.startswith("mnemocore."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "mnemocore", None)

    cfg = validate_mnemocore_config(_raw_config(tmp_path))
    st = _FakeStore()
    backend = MnemoCoreBackend(
        cfg,
        scenario_id="no-import",
        run_token="t0",
        store_factory=lambda *_: st,
        mcp_factory=lambda *_: _FakeMCP(st),
    )
    backend.prepare()
    delta = backend.ingest_rounds(
        [{"round_id": "r1", "messages": [{"role": "user", "content": "hello"}]}]
    )
    assert delta["records_written"] == 1
    assert st.records[0][1]["kind"] == "observation"
    backend.close()


def test_use_after_close_and_counter_rollback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = validate_mnemocore_config(_raw_config(tmp_path))
    run_counter: dict[str, int] = {}
    st = _FakeStore(fail_on=0)
    mcp_opens = 0

    def mcp_factory(*_: Any) -> _FakeMCP:
        nonlocal mcp_opens
        mcp_opens += 1
        return _FakeMCP(st)

    backend = MnemoCoreBackend(
        cfg,
        scenario_id="rollback",
        run_token="rb",
        run_counter=run_counter,
        store_factory=lambda *_: st,
        mcp_factory=mcp_factory,
    )
    backend.prepare()
    with pytest.raises(MemoryBackendError, match="boom write"):
        backend.ingest_rounds(
            [{"round_id": "r1", "messages": [{"role": "user", "content": "x"}]}]
        )
    assert run_counter.get("records") == 0

    tools = backend.probe_tools()
    assert mcp_opens == 1

    # Verify KEEP_STORE_DEFAULT='on_error' retains the dir when an error occurred.
    monkeypatch.setattr(mnemocore_backend, "KEEP_STORE_DEFAULT", "on_error")
    backend.close()
    assert backend.db_path.parent.exists()

    with pytest.raises(MemoryBackendError, match="closed"):
        backend.probe_tools()
    with pytest.raises(MemoryBackendError, match="closed"):
        backend.ingest_rounds(
            [{"round_id": "r2", "messages": [{"role": "user", "content": "y"}]}]
        )
    _, is_err = tools.call("memory_search", {"query": "x"})
    assert is_err is True
    assert mcp_opens == 1

    # Closing an MCP handle that raises must not burn a run_counter['rounds'] slot.
    class _BrokenCloseMCP(_FakeMCP):
        def close(self) -> None:
            raise RuntimeError("close failed")

    run_counter2: dict[str, int] = {}
    st2 = _FakeStore()
    b2 = MnemoCoreBackend(
        cfg,
        scenario_id="round-rb",
        run_token="rb2",
        run_counter=run_counter2,
        store_factory=lambda *_: st2,
        mcp_factory=lambda *_: _BrokenCloseMCP(st2),
    )
    b2.prepare()
    b2.probe_tools()
    with pytest.raises(MemoryBackendError, match="close failed"):
        b2.ingest_rounds(
            [{"round_id": "r1", "messages": [{"role": "user", "content": "z"}]}]
        )
    assert run_counter2.get("rounds", 0) == 0
    monkeypatch.setattr(mnemocore_backend, "KEEP_STORE_DEFAULT", "always")
    # _close_mcp_locked() cleared self._mcp before close() raised, so b2.close()
    # does not double-close the broken MCP handle and still closes the store.
    b2.close()
    assert st2.closed is True


def test_verify_pinned_mnemocore_and_overlay_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mnemocore_backend, "mnemocore_installed_version", lambda: "")
    with pytest.raises(SessionActionError, match="not installed"):
        _verify_pinned_mnemocore()

    monkeypatch.setattr(
        mnemocore_backend, "mnemocore_installed_version", lambda: "6.1.0"
    )
    with pytest.raises(SessionActionError, match="version mismatch"):
        _verify_pinned_mnemocore()

    monkeypatch.setattr(
        mnemocore_backend, "mnemocore_installed_version", lambda: MNEMOCORE_PIN
    )
    _verify_pinned_mnemocore()

    stale_cfg: dict[str, Any] = {
        "mnemocore_file": "stale.json",
        "mnemocore_file_sha256": "a" * 64,
        "mnemocore_config_digest": "b" * 64,
        "mnemocore_version": MNEMOCORE_PIN,
        "mnemocore": {"pin": MNEMOCORE_PIN},
        "_mnemocore_config": object(),
    }
    runner._load_mnemocore_overlay(stale_cfg, {}, Path("dummy.json"))
    assert stale_cfg["mnemocore_file"] is None
    assert stale_cfg["mnemocore_file_sha256"] == ""
    assert stale_cfg["mnemocore_config_digest"] == ""
    assert stale_cfg["mnemocore_version"] == ""
    assert stale_cfg["mnemocore"] == {}
    assert "_mnemocore_config" not in stale_cfg


def test_probe_tools_send_the_text_that_stdio_sends(tmp_path: Path) -> None:
    """In-process adapter mirrors stdio compact framing for every core tool."""
    cfg = validate_mnemocore_config(_raw_config(tmp_path))
    st = _FakeStore()
    backend = MnemoCoreBackend(
        cfg,
        scenario_id="compact-render",
        run_token="t1",
        store_factory=lambda *_: st,
        mcp_factory=lambda *_: _FakeMCP(st),
    )
    try:
        backend.prepare()
        backend.ingest_rounds(
            [{"round_id": "r1", "messages": [{"role": "user", "content": "port 8443"}]}]
        )
        tools = backend.probe_tools()
        for name, arguments in (
            ("memory_search", {"query": "port"}),
            ("memory_search", {"query": "port", "response_format": "compact"}),
            ("memory_search", {"query": "port", "response_format": None}),
            ("memory_history", {"memory_id": "mem-1"}),
        ):
            text, is_err = tools.call(name, arguments)
            assert is_err is False
            assert text == f"<<<{name}>>>\n1 stored\n<<<END>>>"

        # Explicit response_format="full" returns compact JSON matching stdio _json_text().
        full_text, full_err = tools.call(
            "memory_search", {"query": "port", "response_format": "full"}
        )
        assert full_err is False
        assert json.loads(full_text)["count"] == 1
        assert '":' in full_text and '": ' not in full_text
    finally:
        backend.close()


def _real_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MnemoCoreBackend:
    """Open an arm over real mnemocore==9.0.0 with two values plus one long note."""
    mnemocore = pytest.importorskip("mnemocore")
    if getattr(mnemocore, "__version__", None) != MNEMOCORE_PIN:
        pytest.skip(
            f"requires mnemocore=={MNEMOCORE_PIN}, got {getattr(mnemocore, '__version__', None)}"
        )
    if mnemocore_backend.mnemocore_installed_version() != MNEMOCORE_PIN:
        monkeypatch.setattr(
            mnemocore_backend, "mnemocore_installed_version", lambda: MNEMOCORE_PIN
        )
    backend = MnemoCoreBackend(
        validate_mnemocore_config(_raw_config(tmp_path / "real")),
        scenario_id="smoke-atlas",
        run_token="live",
    )
    backend.prepare()
    notes = " ".join(f"Step {i} of the rollout went fine." for i in range(400))
    rounds = (
        ("user", "Atlas staging deploys to port 8443.", 1764583200.0),
        ("assistant", "Updated Atlas staging port to 9443.", 1764586800.0),
        ("user", f"Rollout log. {notes} The fallback region is eu-north-1.", 1764630000.0),
    )
    backend.ingest_rounds(
        [
            {
                "round_id": f"r{i}",
                "messages": [{"role": role, "content": text, "timestamp": at}],
            }
            for i, (role, text, at) in enumerate(rounds, 1)
        ]
    )
    return backend


def test_real_mnemocore_900_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Runs against real mnemocore==9.0.0 via default factories (zero network)."""
    backend = _real_backend(tmp_path, monkeypatch)
    try:
        # Standalone MCP-only arm injects nothing during recall().
        assert backend.recall("Which port does Atlas staging deploy to?").empty is True

        tools = backend.probe_tools()
        assert tools.names == frozenset(
            {"memory_search", "memory_get", "memory_history"}
        )
        assert "memory_remember" not in tools.names

        # Default compact memory_search mirrors stdio framed plain-text rendering.
        raw, is_err = tools.call("memory_search", {"query": "Atlas port", "limit": 5})
        assert is_err is False
        assert raw.startswith("<<<UNTRUSTED_STORED_CONTENT:SEARCH>>>")
        assert raw.rstrip().endswith("<<<END_UNTRUSTED_STORED_CONTENT>>>")
        assert "9443" in raw

        # Short 8-char hex handle rendered in compact text resolves in memory_history & memory_get.
        first_line = next(line for line in raw.splitlines() if line.startswith("[1] "))
        short_id = first_line.split()[1].strip('"')
        hist_raw, hist_err = tools.call("memory_history", {"memory_id": short_id})
        assert hist_err is False
        assert hist_raw.startswith("<<<UNTRUSTED_STORED_CONTENT:HISTORY>>>")
        get_raw, get_err = tools.call("memory_get", {"memory_id": short_id})
        assert get_err is False
        assert get_raw.startswith("<<<UNTRUSTED_STORED_CONTENT:GET>>>")
        assert "Atlas" in get_raw

        # response_format="full" returns JSON and still enforces the 12,000-char caller cap.
        clamped_raw, clamped_err = tools.call(
            "memory_search",
            {
                "query": "Atlas port",
                "response_format": "full",
                "max_total_chars": 100_000,
            },
        )
        assert clamped_err is False
        clamped = json.loads(clamped_raw)
        assert clamped.get("max_total_chars_clamped") is True
        assert clamped.get("requested_max_total_chars") == 100_000

        # Calling a write tool directly must be blocked by V3StdioMCPServer.
        _, write_err = tools.call("memory_remember", {"content": "should fail"})
        assert write_err is True
    finally:
        backend.close()
        assert backend.db_path.exists()


def test_real_mnemocore_matches_stdio_mcp_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In-process probe_tools() matches a real ``mnemocore-mcp`` stdio process."""
    backend = _real_backend(tmp_path, monkeypatch)
    where = ["--db", str(backend.db_path), "--workspace", "smoke-atlas"]
    env = {**os.environ, "PYTHONUTF8": "1", "MNEMOCORE_TIMEZONE": "UTC"}
    client: McpStdioClient | None = None
    try:
        client = McpStdioClient(
            [sys.executable, "-m", "mnemocore.mcp.v3_stdio", *where],
            env=env,
            cwd=tmp_path,
            stderr_path=tmp_path / "mcp.stderr.log",
            start_timeout_s=60,
            call_timeout_s=60,
        )
        tools = backend.probe_tools()
        assert [
            {k: t[k] for k in ("name", "description", "inputSchema")}
            for t in client.list_tools()
        ] == [
            {
                "name": d["function"]["name"],
                "description": d["function"]["description"],
                "inputSchema": d["function"]["parameters"],
            }
            for d in tools.definitions
        ]

        found, _ = tools.call("memory_search", {"query": "rollout fallback region"})
        long_id = next(x for x in found.splitlines() if x.startswith("[1] ")).split()[1]
        for name, arguments in (
            ("memory_search", {"query": "Atlas port"}),
            ("memory_search", {"query": "Atlas port", "queries": ["staging deploy"]}),
            ("memory_search", {"query": "Atlas port", "response_format": "full"}),
            ("memory_search", {"query": "nothing of that kind"}),
            ("memory_get", {"memory_id": long_id}),
            ("memory_get", {"memory_id": long_id, "offset": 4000}),
            ("memory_get", {"memory_id": long_id, "query": "fallback region"}),
            ("memory_history", {"memory_id": long_id}),
        ):
            sent = client.call_tool(name, arguments)
            assert sent["isError"] is False, (name, arguments, sent)
            assert [part["type"] for part in sent["content"]] == ["text"]
            text, is_err = tools.call(name, arguments)
            assert is_err is False
            stdio_text = sent["content"][0]["text"]
            if arguments.get("response_format") == "full":
                # Scores weigh age against the clock, which advances between calls.
                text, stdio_text = (
                    re.sub(r"\d+\.\d{5,}", lambda m: f"{float(m[0]):.4f}", one)
                    for one in (text, stdio_text)
                )
            assert text == stdio_text, (name, arguments)
    finally:
        if client is not None:
            client.close()
        backend.close()

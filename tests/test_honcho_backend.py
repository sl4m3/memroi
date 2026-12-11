"""Offline tests for the honcho arm backend (no Docker, no node, no network)."""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from harness import honcho_backend as hb
from harness.mem0_oss_backend import MemoryBackendError
from harness.session_action_baselines import SessionActionError
from tests.honcho_fakes import (
    RUN_BASE_URL,
    RUN_MODEL,
    FakePluginHooks,
    FakeServer,
    load_raw,
    resolved_for_tests,
    resolved_shipped,
    segment,
)

BASE_TS = 1_765_400_000.0


def _backend(tmp_path, hooks=None, server=None, **kwargs):
    resolved = kwargs.pop("resolved", None) or resolved_for_tests(tmp_path)
    return hb.HonchoBackend(
        resolved,
        scenario_id=kwargs.pop("scenario_id", "K1"),
        workdir=tmp_path / "work",
        budget_tokens=kwargs.pop("budget_tokens", 4096),
        top_k=kwargs.pop("top_k", 50),
        server=server or FakeServer(),
        hook_runner=hooks or FakePluginHooks(),
        run_token="tok1",
        sleep_fn=lambda _s: None,
        **kwargs,
    )


# -- config --------------------------------------------------------------------


def test_shipped_config_validates_and_is_local_only():
    resolved = resolved_shipped()
    assert resolved.server_version == "3.8.0"
    assert "@sha256:" in resolved.image_ref
    assert "@sha256:" in resolved.database_image_ref
    assert "@sha256:" in resolved.cache_image_ref
    assert resolved.embedding_dimensions <= 2000
    pins = resolved.plugin_pins()
    assert pins["package"] == "@honcho-ai/codex-honcho"
    assert pins["version"] == "0.1.1"
    redacted = json.dumps(resolved.redacted_dict())
    assert "honcho.dev" not in redacted
    # LLM inherits the run's model; no Honcho cloud key exists anywhere.
    assert "HONCHO_API_KEY" not in json.dumps(load_raw())


def test_config_rejects_unknown_key():
    raw = load_raw()
    raw["cloud"] = {"api_key_env": "HONCHO_API_KEY"}
    with pytest.raises(SessionActionError):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_config_rejects_dimensions_over_pgvector_hnsw_cap():
    raw = load_raw()
    raw["embedding"]["dimensions"] = 2048
    with pytest.raises(SessionActionError, match="2000"):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_config_rejects_unpinned_image():
    raw = load_raw()
    raw["image"]["tag"] = "latest"
    with pytest.raises(SessionActionError):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_config_rejects_barrier_shorter_than_deriver_batching():
    raw = load_raw()
    raw["limits"]["barrier_timeout_s"] = 600
    with pytest.raises(SessionActionError, match="barrier"):
        hb.validate_honcho_config(raw, run_base_url=RUN_BASE_URL, run_model=RUN_MODEL)


def test_workspace_name_is_per_family():
    assert hb.honcho_workspace_name("tok1", "K1") != hb.honcho_workspace_name("tok1", "K2")
    assert hb.honcho_workspace_name("tok1", "K1").startswith("memroi-hon-")


# -- parsing helpers -------------------------------------------------------------


def test_recall_items_keep_memory_lines_only():
    text = "\n".join(
        [
            '<honcho-memory peer="user">',
            "- The user prefers pnpm",
            "- Deploys on Fridays",
            "Profile: Name: Stas",
            "</honcho-memory>",
            "Honcho memory tools are available via MCP.",
            "View this session in Honcho: https://app.honcho.dev/x",
        ]
    )
    items, open_tag, dropped = hb.honcho_recall_items(text)
    assert items == ["- The user prefers pnpm", "- Deploys on Fridays", "Profile: Name: Stas"]
    assert open_tag == '<honcho-memory peer="user">'
    assert dropped == 2
    assert all("honcho.dev" not in item for item in items)


def test_extract_tool_events_pairs_calls_with_results():
    events, orphans, without = hb.extract_tool_events(segment("r1", BASE_TS)["messages"])
    assert orphans == 0 and without == 0
    assert len(events) == 1
    assert events[0]["tool_name"] == "terminal"
    assert events[0]["tool_response"] == "README.md"
    assert events[0]["timestamp"] == BASE_TS + 2


# -- ingest / barrier ------------------------------------------------------------


def test_ingest_feeds_hooks_in_codex_order_and_settles(tmp_path):
    hooks = FakePluginHooks()
    server = FakeServer()
    backend = _backend(tmp_path, hooks=hooks, server=server)
    stats = backend.ingest_rounds([segment("r1", BASE_TS), segment("r2", BASE_TS + 100)])
    assert stats["captures"] == 2
    assert stats["tool_fed"] == 2 and stats["tool_queued"] == 2
    assert stats["hook_failures"] == 0
    assert stats["metering_complete"] is True
    assert stats["queue_drained_last"] is True
    assert stats["extraction_calls"] > 0
    assert hooks.verbs() == [
        "recall",
        "prompt",
        "observe",
        "writeback",
        "prompt",
        "observe",
        "writeback",
    ]
    observe = [c for c in hooks.calls if c["verb"] == "observe"]
    # Tool observations run on the recorded clock through the preload.
    assert observe[0]["env"]["MEMROI_HOOK_CLOCK_MS"] == str(int((BASE_TS + 2) * 1000))
    assert "--import" in observe[0]["argv"]
    others = [c for c in hooks.calls if c["verb"] != "observe"]
    assert all("MEMROI_HOOK_CLOCK_MS" not in c["env"] for c in others)
    # The plugin config points only at the local server.
    config = json.loads((backend._seed_home / "config.json").read_text())
    assert config["hosts"]["codex"]["endpoint"]["baseUrl"] == server.base_url
    assert config["hosts"]["codex"]["workspace"] == backend.workspace
    assert config["peerName"] == "user"


def test_hook_env_carries_no_host_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_API_KEY", "secret-should-not-leak")
    monkeypatch.setenv("HONCHO_API_KEY", "cloud-should-not-leak")
    hooks = FakePluginHooks()
    backend = _backend(tmp_path, hooks=hooks)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    for call in hooks.calls:
        assert "MODEL_API_KEY" not in call["env"]
        assert "HONCHO_API_KEY" not in call["env"]
        assert set(call["env"]) <= {
            "PATH",
            "HOME",
            "HONCHO_CONFIG_DIR",
            "TZ",
            "LANG",
            "MEMROI_HOOK_CLOCK_MS",
        }


def test_flush_retries_then_fails_when_queue_never_delivers(tmp_path):
    hooks = FakePluginHooks()
    hooks.deliver = False
    backend = _backend(tmp_path, hooks=hooks)
    with pytest.raises(MemoryBackendError, match="undelivered"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert hooks.verbs().count("flush") == hb._MAX_FLUSH_ATTEMPTS


def test_barrier_waits_for_deriver_then_times_out(tmp_path):
    server = FakeServer()
    server.statuses = [{"pending_work_units": 3, "in_progress_work_units": 1}] * 10_000
    ticks = iter(range(0, 10_000_000, 600))
    backend = _backend(tmp_path, server=server, clock=lambda: float(next(ticks)))
    with pytest.raises(MemoryBackendError, match="not drained"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert backend.stats()["queue_drained_last"] is False


def test_barrier_drains_after_busy_polls(tmp_path):
    server = FakeServer()
    server.statuses = [
        {"pending_work_units": 2, "in_progress_work_units": 0},
        {"pending_work_units": 0, "in_progress_work_units": 1},
    ]
    backend = _backend(tmp_path, server=server)
    stats = backend.ingest_rounds([segment("r1", BASE_TS)])
    assert stats["queue_drained_last"] is True
    assert server.status_calls >= 3


def test_metered_zero_fails_loudly(tmp_path):
    server = FakeServer()
    server.meter = False
    backend = _backend(tmp_path, server=server)
    with pytest.raises(MemoryBackendError, match="metered zero"):
        backend.ingest_rounds([segment("r1", BASE_TS)])


def test_no_capture_fails(tmp_path):
    class NoWriteback(FakePluginHooks):
        def __call__(self, argv, payload_text, **kw):
            if argv[-1] == "writeback":
                self.calls.append({"verb": "writeback", "env": {}, "argv": argv})
                return 1, "", "boom"
            return super().__call__(argv, payload_text, **kw)

    backend = _backend(tmp_path, hooks=NoWriteback())
    with pytest.raises(MemoryBackendError, match="no captures"):
        backend.ingest_rounds([segment("r1", BASE_TS, with_tool=False)])


def test_dream_gate_uses_developer_threshold_on_recorded_clock(tmp_path):
    server = FakeServer()
    backend = _backend(tmp_path, server=server)
    threshold = backend.config.dream_document_threshold
    # Below threshold: no dream.
    server.conclusions = {"user": threshold - 1}
    backend.ingest_rounds([segment("r1", BASE_TS)])
    assert server.dreams == []
    # Threshold reached for the user peer: one dream, self-observation.
    server.conclusions = {"user": threshold + 5}
    backend.ingest_rounds([segment("r2", BASE_TS + 60)])
    assert server.dreams == [
        (backend.workspace, "user", "user", backend.session_name)
    ]
    # More documents but less than min hours later on the recorded clock: none.
    server.conclusions = {"user": 2 * threshold + 10}
    backend.ingest_rounds([segment("r3", BASE_TS + 120)])
    assert len(server.dreams) == 1
    # Past min hours on the recorded clock: the second dream fires.
    hours = backend.config.dream_min_hours_between_dreams
    server.conclusions = {"user": 3 * threshold + 20}
    backend.ingest_rounds([segment("r4", BASE_TS + hours * 3600 + 200)])
    assert len(server.dreams) == 2
    assert backend.stats()["dreams_scheduled"] == 2


def test_barrier_fails_when_queue_status_unknown(tmp_path):
    # F2: queue status None (e.g. a 404 from the honcho server, which
    # HonchoServer now maps to None) is not "drained": the barrier
    # waits and then fails loudly at its deadline.
    server = FakeServer()
    server.queue_status = lambda _ws: None
    ticks = iter(range(0, 10_000_000, 600))
    backend = _backend(tmp_path, server=server, clock=lambda: float(next(ticks)))
    with pytest.raises(MemoryBackendError, match="not drained"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert backend.stats()["queue_drained_last"] is False


def test_dream_gate_fails_closed_when_count_unknown(tmp_path):
    # F3: an unreadable explicit-conclusion count must fail the stage,
    # not silently skip the dream.
    server = FakeServer()
    server.explicit_conclusion_count = lambda *_a: None
    backend = _backend(tmp_path, server=server)
    with pytest.raises(MemoryBackendError, match="count unknown"):
        backend.ingest_rounds([segment("r1", BASE_TS)])
    assert server.dreams == []


def test_dream_gate_fails_closed_without_recorded_clock(tmp_path):
    # F3: with no recorded source clock the min-hours threshold cannot
    # be evaluated, so the gate errors instead of scheduling (which
    # would bypass the 8h rule) or skipping silently.
    server = FakeServer()
    backend = _backend(tmp_path, server=server)
    threshold = backend.config.dream_document_threshold
    server.conclusions = {"user": threshold + 5, "assistant": threshold + 5}
    assert backend._history_floor is None
    with pytest.raises(MemoryBackendError, match="no recorded source clock"):
        backend._dream_gate(1e18)
    assert server.dreams == []


def test_dream_gate_fails_closed_without_schedule_endpoint(tmp_path):
    server = FakeServer()
    server.schedule_dream = None
    backend = _backend(tmp_path, server=server)
    backend._history_floor = BASE_TS
    with pytest.raises(MemoryBackendError, match="schedule_dream"):
        backend._dream_gate(1e18)


def test_round_cap_per_probe(tmp_path):
    resolved = resolved_for_tests(tmp_path, max_rounds_per_probe=1)
    backend = _backend(tmp_path, resolved=resolved)
    with pytest.raises(MemoryBackendError, match="round cap"):
        backend.ingest_rounds([segment("r1", BASE_TS), segment("r2", BASE_TS + 10)])
    assert backend.stats()["cap_exceeded"] is True


def test_pin_mismatch_is_config_error(tmp_path):
    resolved = resolved_for_tests(tmp_path)
    Path(resolved.plugin_root, "dist", "codex-honcho.mjs").write_text("// changed\n")
    backend = _backend(tmp_path, resolved=resolved)
    with pytest.raises(SessionActionError, match="sha256 mismatch"):
        backend.prepare()


# -- recall ----------------------------------------------------------------------


def test_recall_reads_through_fork_and_strips_non_memory(tmp_path):
    hooks = FakePluginHooks()
    backend = _backend(tmp_path, hooks=hooks)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    seed_queue_before = backend._queue_lines(backend._seed_home, backend._seed_session_id())
    ctx = backend.recall("which package manager?", probe_id="K1-p1")
    assert ctx.text.startswith('<honcho-memory peer="user">')
    assert "- The user prefers pnpm" in ctx.text
    assert "Profile: Name: Stas" in ctx.text
    assert "honcho.dev" not in ctx.text and "MCP" not in ctx.text
    assert ctx.item_count == 3
    assert ctx.diagnostics["non_memory_lines_dropped"] == 2
    # The fork wrote nothing to the seed queue.
    assert (
        backend._queue_lines(backend._seed_home, backend._seed_session_id())
        == seed_queue_before
    )
    fork_calls = [c for c in hooks.calls if "home_fork_" in c["env"]["HONCHO_CONFIG_DIR"]]
    assert [c["verb"] for c in fork_calls] == ["recall", "prompt"]
    assert fork_calls[1]["payload"]["prompt"] == "which package manager?"


def test_recall_ignores_top_k_but_respects_budget(tmp_path):
    hooks = FakePluginHooks()
    hooks.representation_lines = [f"fact number {i} " + "x" * 40 for i in range(30)]
    # No harness item cap: top_k=10 cuts nothing, only an explicit
    # budget (FTS5-style) can.
    backend = _backend(tmp_path, hooks=hooks, top_k=10, budget_tokens=80)
    ctx = backend.recall("q", probe_id="p")
    assert ctx.tokens <= 80
    assert ctx.omitted_count == ctx.diagnostics["returned_count"] - ctx.item_count
    assert ctx.diagnostics["context_limit"] is None
    uncapped = _backend(tmp_path / "uncapped", hooks=hooks, top_k=10, budget_tokens=None)
    full = uncapped.recall("q", probe_id="p")
    assert full.item_count == full.diagnostics["returned_count"] > 10
    assert full.omitted_count == 0


def test_recall_retries_then_fails_without_context_cache(tmp_path):
    hooks = FakePluginHooks()
    hooks.recall_ok = False
    sleeps: list[float] = []
    backend = _backend(tmp_path, hooks=hooks)
    backend._sleep = sleeps.append
    with pytest.raises(MemoryBackendError, match="fork recall failed"):
        backend.recall("q", probe_id="p")
    assert sleeps == list(hb._RECALL_RETRY_BACKOFFS_S)
    assert backend.stats()["recall_retries"] == len(hb._RECALL_RETRY_BACKOFFS_S)


def test_stats_delta_counts_per_probe(tmp_path):
    backend = _backend(tmp_path)
    backend.ingest_rounds([segment("r1", BASE_TS)])
    before = backend.stats()
    backend.ingest_rounds([segment("r2", BASE_TS + 10)])
    delta = backend.stats_delta(before)
    assert delta["captures"] == 1
    assert delta["rounds_submitted"] == 1
    assert delta["mcp_tool_calls"] == 0


# -- real plugin against the fake API ------------------------------------------------


def _real_plugin_root() -> Path | None:
    value = os.environ.get("HONCHO_PLUGIN_ROOT")
    if not value:
        return None
    root = Path(value).expanduser()
    return root if (root / "dist" / "codex-honcho.mjs").is_file() else None


@pytest.mark.skipif(
    _real_plugin_root() is None or shutil.which("node") is None,
    reason="needs HONCHO_PLUGIN_ROOT (tools/fetch_honcho_plugin.py) and node",
)
def test_real_plugin_against_fake_api(tmp_path):
    import dataclasses

    from tests.fake_honcho_api import FakeHonchoApi

    resolved = resolved_shipped()
    resolved = dataclasses.replace(
        resolved,
        plugin_root=str(_real_plugin_root()),
        runtime=shutil.which("node"),
        limits=dataclasses.replace(resolved.limits, settle_s=0.0, poll_interval_s=0.05),
    )
    api = FakeHonchoApi(representation="The user prefers pnpm", peer_card=["Name: Stas"])
    api.start()
    try:
        server = FakeServer()
        server.base_url = api.base_url
        backend = hb.HonchoBackend(
            resolved,
            scenario_id="K1",
            workdir=tmp_path / "work",
            budget_tokens=4096,
            top_k=50,
            server=server,
            run_token="tok1",
        )
        stats = backend.ingest_rounds([segment("r1", BASE_TS)])
        assert stats["captures"] == 1
        assert stats["hook_failures"] == 0
        assert stats["tool_fed"] == 1 and stats["tool_queued"] == 1
        contents = [
            m.get("content", "")
            for (workspace, _session), rows in api.messages.items()
            if workspace == backend.workspace
            for m in rows
        ]
        assert any(c.startswith("[tool]") for c in contents)
        ctx = backend.recall("q", probe_id="p1")
        assert "pnpm" in ctx.text
        assert "honcho.dev" not in ctx.text
    finally:
        api.stop()

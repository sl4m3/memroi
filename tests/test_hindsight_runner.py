"""Offline runner test for the hindsight arm (plan phase 5).

Drives the canonical runner on the mini config with fake server /
fake backend seams (no docker, no hook subprocess, no network): the
bundle must be written and verify, the manifest must carry the
hindsight block with deviations and ``continuous.expected_captures``,
the aggregate memory stats must be ``metered_proxy``, and costs must
split into agent+judge vs memory.
"""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from harness import hindsight_backend as hb  # noqa: E402
from harness import reme_backend as rb  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from harness.session_action_baselines import MemoryContext  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

MINI_CONFIG = ROOT / "configs" / "scenarios" / "mini.json"
COST_PER_CAPTURE = 0.001


class FakeProxyStub:
    def snapshot(self) -> dict:
        return {
            "llm_calls": 0,
            "llm_prompt_tokens": 0,
            "llm_completion_tokens": 0,
            "llm_cached_tokens": 0,
            "llm_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "last_activity_ts": None,
        }


class FakeHindsightServer:
    """One-server stand-in: banks are names only."""

    def __init__(self, resolved, **kwargs) -> None:
        self.image_digest = resolved.image_digest
        self.database_digest = resolved.database_digest
        self.api_version = "0.10.2"
        self.container_starts_ms: list[float] = [12.5]
        self.base_url = "http://127.0.0.1:18888"
        self.proxy = FakeProxyStub()
        self.started_families: list[str] = []
        self.kwargs = kwargs
        self.closed = False

    def start(self) -> None:
        self.started = True

    def start_family(self, scenario_id: str) -> str:
        self.started_families.append(str(scenario_id))
        return hb.hindsight_bank_id("fake-token", str(scenario_id))

    def health(self) -> bool:
        return True

    def operations(self, bank_id: str) -> list[dict]:
        return []

    def close(self) -> None:
        self.closed = True


class FakeHindsightBackend:
    """Per-family backend counting complete segments as captures."""

    name = "hindsight"

    def __init__(
        self,
        resolved,
        *,
        scenario_id: str,
        workdir,
        budget_tokens: int,
        top_k: int,
        server,
        run_token: str,
        run_counter: dict,
        run_lock: threading.Lock,
        guard,
    ) -> None:
        self.scenario_id = scenario_id
        self.guard = guard
        self._cumulative = {
            "scenario_id": scenario_id,
            "captures": 0,
            "capture_missing": 0,
            "segments_incomplete": 0,
            "dropped_tool_messages": 0,
            "dropped_intermediate_assistant": 0,
            "dropped_system_messages": 0,
            "seed_recall_calls": 0,
            "hook_calls": 0,
            "hook_failures": 0,
            "recall_calls": 0,
            "search_calls": 0,
            "extraction_calls": 0,
            "extraction_prompt_tokens": 0,
            "extraction_completion_tokens": 0,
            "extraction_cached_tokens": 0,
            "extraction_cost_usd": 0.0,
            "embedding_calls": 0,
            "embedding_tokens": 0,
            "embedding_cost_usd": 0.0,
            "metering_complete": False,
            "cap_exceeded": False,
            "retain_operations_completed": 0,
            "pending_operations": 0,
            "seeding_operations_observed": 0,
            "pages_refreshed": 0,
            "flush_calls": 0,
            "mcp_tool_calls": 0,
            "error": None,
        }

    def prepare(self) -> None:
        return None

    def ingest_rounds(self, segments) -> dict:
        for record in segments:
            _records, _u, _f, complete, dropped = rb.build_codex_transcript(
                record["messages"],
                turn_id=str(record["round_id"]),
                session_id="fake",
                base_ts=0.0,
            )
            self._cumulative["dropped_tool_messages"] += dropped[
                "dropped_tool_messages"
            ]
            self._cumulative["dropped_intermediate_assistant"] += dropped[
                "dropped_intermediate_assistant"
            ]
            self._cumulative["seed_recall_calls"] += 1
            self._cumulative["hook_calls"] += 3
            if not complete:
                self._cumulative["segments_incomplete"] += 1
                continue
            self._cumulative["captures"] += 1
            self._cumulative["retain_operations_completed"] += 1
            self._cumulative["extraction_calls"] += 1
            self._cumulative["extraction_prompt_tokens"] += 100
            self._cumulative["extraction_completion_tokens"] += 50
            self._cumulative["embedding_calls"] += 1
            self._cumulative["embedding_tokens"] += 20
            self._cumulative["extraction_cost_usd"] += COST_PER_CAPTURE
            self._cumulative["metering_complete"] = True
            if self.guard is not None:
                self.guard.reserve()
                self.guard.record_cost(COST_PER_CAPTURE)
        self._cumulative["metering_complete"] = True
        return self.stats()

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        self._cumulative["recall_calls"] += 1
        self._cumulative["search_calls"] = self._cumulative["recall_calls"]
        return MemoryContext(
            text="canned hindsight fact",
            chunks=["canned hindsight fact"],
            tokens=3,
            item_count=1,
            omitted_count=0,
            diagnostics={
                "backend": "hindsight",
                "probe_read_path": "plugin_hook_fork_recall_only",
                "probe_id": probe_id,
            },
        )

    def stats(self) -> dict:
        row = dict(self._cumulative)
        row["rounds_submitted"] = row["captures"]
        return row

    def stats_delta(self, before: dict) -> dict:
        after = self.stats()
        row: dict[str, Any] = {"scenario_id": self.scenario_id}
        for key, value in after.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                row[key] = value - float(before.get(key) or 0)
                if isinstance(value, int):
                    row[key] = int(row[key])
        row["metering_complete"] = bool(after.get("metering_complete"))
        row["cap_exceeded"] = False
        row["mcp_tool_calls"] = 0
        row["error"] = None
        return row

    def close(self) -> None:
        return None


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
    config.pop("_mem0_config", None)
    config["mem0_file"] = None
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0"] = {}
    config.pop("_ledgermind_config", None)
    config["ledgermind_file"] = None
    config["ledgermind_file_sha256"] = ""
    config["ledgermind_config_digest"] = ""
    config["ledgermind"] = {}
    config["ledgermind_shards"] = None
    config.pop("_reme_config", None)
    config["reme_file"] = None
    config["reme_file_sha256"] = ""
    config["reme_config_digest"] = ""
    config["reme"] = {}
    config["reme_shards"] = None
    config.pop("_hindsight_config", None)
    config["hindsight_file"] = None
    config["hindsight_file_sha256"] = ""
    config["hindsight_config_digest"] = ""
    config["hindsight_plugin_sha256"] = ""
    config["hindsight"] = {}
    return config


def _resolved_hindsight():
    raw = json.loads((ROOT / "configs" / "hindsight.json").read_text(encoding="utf-8"))
    return hb.validate_hindsight_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )


def _offline_hindsight_config(tmp_path: Path) -> dict:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["hindsight"]
    config["_hindsight_config"] = _resolved_hindsight()
    config["_hindsight_server_factory"] = lambda resolved, **kw: FakeHindsightServer(
        resolved, **kw
    )
    config["_hindsight_backend_factory"] = lambda resolved, **kw: FakeHindsightBackend(
        resolved, **kw
    )
    config["hindsight_file_sha256"] = "a" * 64
    config["hindsight_config_digest"] = "sha256:" + "b" * 64
    config["hindsight_plugin_sha256"] = "sha256:" + "c" * 64
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-hindsight.json")
    config["hindsight"] = dict(shipped["hindsight"])
    runner.validate_config(config)
    return config


def test_runner_offline_full_run_with_fake_hindsight_server_and_backend(tmp_path):
    config = _offline_hindsight_config(tmp_path)

    families = runner._hindsight_families(runner.build_jobs(config)[0])
    expected = runner._hindsight_expected_captures(config, families)
    assert expected > 0

    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "hindsight"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["hindsight_file_sha256"] == "a" * 64
    block = manifest["hindsight"]
    assert block["render_deviation"] == hb.HINDSIGHT_RENDER_DEVIATION
    assert block["probe_read_path"] == "plugin_hook_fork_recall_only"
    assert block["continuous"]["expected_captures"] == expected
    assert block["continuous"]["scope"] == "hindsight-bank:{scenario_id}"
    assert block["continuous"]["part2_format"] == "full_round"
    assert any("pgvectorscale" in item for item in block["deviations"])
    assert any("encoding_format" in item for item in block["deviations"])
    assert block["metering"]["status"] == "metered_proxy"
    assert block["server"]["image_digest"] == _resolved_hindsight().image_digest
    assert block["server"]["database_digest"] == (_resolved_hindsight().database_digest)
    assert block["image"] == _resolved_hindsight().image_ref
    assert block["plugin"]["package"] == "@vectorize-io/hindsight-coding-agents"

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    assert extraction["captures"] == expected
    assert extraction["extraction_calls"] == expected
    assert extraction["metering_complete"] is True
    assert extraction["seeding_operations_observed"] == 0
    assert extraction["mcp_tool_calls"] == 0
    probes = [
        json.loads(line)
        for line in (bundle_dir / "probes.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert metrics["probes_total"] == len(probes) == 3
    assert all(row["status"] != "memory_error" for row in probes)

    costs = metrics["costs"]
    assert costs["memory_cost_usd"] == extraction["extraction_cost_usd"]
    assert costs["agent_and_judge_cost_usd"] == pytest.approx(
        costs["cost_usd"] - costs["memory_cost_usd"]
    )
    assert costs["cost_usd"] == pytest.approx(
        costs["agent_and_judge_cost_usd"] + costs["memory_cost_usd"]
    )


def test_telescope_reconciliation_compares_settled_to_final_minus_baseline0():
    final = {
        "llm_calls": 10,
        "llm_prompt_tokens": 10000,
        "llm_completion_tokens": 1000,
        "llm_cached_tokens": 0,
        "llm_cost_usd": 0.010,
        "embedding_calls": 3,
        "embedding_tokens": 60,
    }
    baseline0 = dict(
        final,
        llm_calls=1,
        llm_prompt_tokens=1000,
        llm_completion_tokens=100,
        llm_cost_usd=0.001,
    )

    class _Server:
        proxy_baseline0 = baseline0

        class _Proxy:
            @staticmethod
            def snapshot():
                return dict(final)

        proxy = _Proxy()

    counter = {
        "hindsight_settled_llm_calls": 9,
        "hindsight_settled_llm_prompt_tokens": 9000,
        "hindsight_settled_llm_completion_tokens": 900,
        "hindsight_settled_llm_cached_tokens": 0,
        "hindsight_settled_llm_cost_usd": 0.009,
    }
    assert runner._hindsight_telescope_reconciles(_Server(), counter) is True
    counter["hindsight_settled_llm_calls"] = 8
    assert runner._hindsight_telescope_reconciles(_Server(), counter) is False
    # Fake seams without settled totals keep the old contract (skip).
    assert runner._hindsight_telescope_reconciles(_Server(), {}) is None


def test_run_shares_one_limiter_between_agent_and_hindsight_server(
    tmp_path, monkeypatch
):
    """One run-wide bucket object: agent provider + hindsight server.

    Offline run() must not start egress proxies (no live routing), but
    the single limiter created in run() is passed to both the chat
    provider factory (agent path) and the hindsight server.
    """

    config = _offline_hindsight_config(tmp_path)
    config["provider_rpm"] = 60
    config["provider_tpm"] = 1_000_000
    runner.validate_config(config)

    captured: dict[str, list] = {"agent": [], "server": [], "gateway": []}
    real_create = runner.create_chat_provider
    real_make_server = runner._make_hindsight_server

    def capturing_create(*args, **kwargs):
        captured["agent"].append(kwargs.get("quota_limiter"))
        return real_create(*args, **kwargs)

    def capturing_make_server(*args, **kwargs):
        captured["server"].append(kwargs.get("limiter"))
        captured["gateway"].append(kwargs.get("gateway"))
        return real_make_server(*args, **kwargs)

    monkeypatch.setattr(runner, "create_chat_provider", capturing_create)
    monkeypatch.setattr(runner, "_make_hindsight_server", capturing_make_server)

    runner.run(config)

    assert captured["agent"], "agent provider factory was never called"
    assert captured["server"], "hindsight server factory was never called"
    shared = captured["agent"][0]
    assert shared is not None and shared.enabled is True
    assert all(item is shared for item in captured["agent"])
    assert all(item is shared for item in captured["server"])
    assert captured["gateway"] and all(item is None for item in captured["gateway"])
    assert not (tmp_path / config["name"] / "provider_proxy").exists()


def test_aggregate_hindsight_surfaces_family_errors():
    # Retry5 defect 2: poisoned-family failure texts must reach
    # metrics diagnostics via the aggregate, not vanish.
    config = {"_hindsight_config": _resolved_hindsight()}
    rows = [
        {
            "scenario_id": "E1",
            "error": "MemoryBackendError: barrier timeout pending_ids=['op-1']",
            "fork_errors": ["hindsight: fork home creation failed: OSError: x"],
            "metering_complete": False,
        },
        {
            "scenario_id": "E2",
            "error": None,
            "fork_errors": [],
            "metering_complete": True,
        },
    ]
    agg = runner._aggregate_hindsight_stats(config, rows)
    assert agg["family_errors"] == [
        {
            "scenario_id": "E1",
            "error": "MemoryBackendError: barrier timeout pending_ids=['op-1']; "
            "hindsight: fork home creation failed: OSError: x",
        }
    ]
    assert agg["metering_complete"] is False


class _LateSettleBackend(FakeHindsightBackend):
    """Books one late ledger tail entry at arm-end settle time."""

    def settle_after_probes(self) -> None:
        self._cumulative["extraction_calls"] += 1
        self._cumulative["extraction_prompt_tokens"] += 100
        self._cumulative["extraction_completion_tokens"] += 50
        self._cumulative["embedding_calls"] += 1
        self._cumulative["embedding_tokens"] += 20
        self._cumulative["extraction_cost_usd"] += COST_PER_CAPTURE
        self._cumulative["metering_complete"] = True


def test_arm_end_final_settle_books_late_tail_into_rows(tmp_path):
    # Retry5 defect 3: a settle after the pool must attribute any
    # residual delta to the family's stage rows so the aggregate
    # extraction totals include the tail.
    config = _offline_hindsight_config(tmp_path)
    config["_hindsight_backend_factory"] = lambda resolved, **kw: _LateSettleBackend(
        resolved, **kw
    )
    families = runner._hindsight_families(runner.build_jobs(config)[0])
    n_families = len(families)
    expected = runner._hindsight_expected_captures(config, families)
    assert n_families > 0 and expected > 0

    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "hindsight"
    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["extraction_calls"] == expected + n_families
    assert extraction["metering_complete"] is True
    assert extraction["family_errors"] == []

"""Offline runner test for the reme arm (plan §8).

Drives the canonical runner on the mini config with fake shard
server / fake backend seams (no docker, no hook subprocess, no
network): the bundle must be written and verify, the manifest must
carry the reme block with deviations and
``continuous.expected_captures``, the aggregate memory stats must be
``metered_proxy``, and costs must split into agent+judge vs memory.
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


class FakeRemeServer:
    """Shard stand-in: container per family is a no-op recording call."""

    def __init__(self, resolved, **kwargs) -> None:
        self.image_digest = resolved.image_digest
        self.container_starts_ms: list[float] = [12.5]
        self.base_url = "http://127.0.0.1:9"
        self.proxy = FakeProxyStub()
        self.started_families: list[str] = []
        self.closed = False

    @property
    def mcp_url(self) -> str:
        return f"{self.base_url}/mcp"

    def start(self) -> None:
        self.started = True

    def start_family(self, scenario_id: str) -> Path:
        self.started_families.append(str(scenario_id))
        return Path(self.base_url)

    def health(self) -> bool:
        return True

    def status(self) -> dict:
        return {"healthy": True, "n_chunks": 1, "n_chunks_with_embedding": 1}

    def app_config(self) -> dict:
        return {}

    def close(self) -> None:
        self.closed = True


class FakeRemeBackend:
    """Per-family backend counting complete segments as captures."""

    name = "reme"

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
        # Fake proxy settles every stage (nothing unmetered to report).
        self._cumulative["metering_complete"] = True
        return self.stats()

    def recall(self, query: str, *, probe_id: str | None = None) -> MemoryContext:
        self._cumulative["recall_calls"] += 1
        self._cumulative["search_calls"] = self._cumulative["recall_calls"]
        return MemoryContext(
            text="canned reme fact",
            chunks=["canned reme fact"],
            tokens=3,
            item_count=1,
            omitted_count=0,
            diagnostics={
                "backend": "reme",
                "probe_read_path": "hook_fork_recall_only",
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
    return config


def _resolved_reme():
    raw = json.loads((ROOT / "configs" / "reme.json").read_text(encoding="utf-8"))
    return rb.validate_reme_config(
        raw, run_base_url="https://api.meta.ai/v1", run_model="muse-ember-1.1"
    )


def test_runner_offline_full_run_with_fake_reme_server_and_backend(tmp_path):
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["reme"]
    config["reme_shards"] = 1
    config["_reme_config"] = _resolved_reme()
    config["_reme_server_factory"] = lambda resolved, **kw: FakeRemeServer(
        resolved, **kw
    )
    config["_reme_backend_factory"] = lambda resolved, **kw: FakeRemeBackend(
        resolved, **kw
    )
    config["reme_file_sha256"] = "a" * 64
    config["reme_config_digest"] = "sha256:" + "b" * 64
    # Seed block exactly as load_config builds it for all-reme.json
    # (_trim_offline cleared the shipped mini reme sidecar, so transplant
    # the shipped seed).
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-reme.json")
    config["reme"] = dict(shipped["reme"])
    runner.validate_config(config)

    families = runner._reme_families(runner.build_jobs(config)[0])
    expected = runner._reme_expected_captures(config, families)
    assert expected > 0

    runner.run(config)
    bundle_dir = tmp_path / config["name"] / "reme"
    assert sab.verify_action_bundle(bundle_dir)["ok"] is True

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reme_file_sha256"] == "a" * 64
    reme_block = manifest["reme"]
    assert reme_block["render_deviation"] == rb.REME_RENDER_DEVIATION
    assert reme_block["probe_read_path"] == "hook_fork_recall_only"
    assert reme_block["continuous"]["expected_captures"] == expected
    assert reme_block["continuous"]["part2_format"] == "full_round"
    assert any("hybrid 2048d" in item for item in reme_block["deviations"])
    assert reme_block["metering"]["status"] == "metered_proxy"
    assert reme_block["shards"][0]["image_digest"] == _resolved_reme().image_digest
    full_image = _resolved_reme().image_ref
    assert reme_block["image"] == full_image

    metrics = json.loads((bundle_dir / "metrics.json").read_text(encoding="utf-8"))
    extraction = metrics["memory_extraction"]
    assert extraction["status"] == "metered_proxy"
    assert extraction["captures"] == expected
    assert extraction["extraction_calls"] == expected
    assert extraction["metering_complete"] is True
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


def test_run_shares_one_limiter_between_agent_and_reme_shards(tmp_path, monkeypatch):
    """One run-wide bucket object: agent provider + ReMe shard proxy.

    Offline run() must not start egress proxies (no live routing), but
    the single limiter created in run() is passed to both the chat
    provider factory (agent path) and every ReMe shard server.
    """

    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["reme"]
    config["reme_shards"] = 1
    config["provider_rpm"] = 60
    config["provider_tpm"] = 1_000_000
    config["_reme_config"] = _resolved_reme()
    config["_reme_server_factory"] = lambda resolved, **kw: FakeRemeServer(
        resolved, **kw
    )
    config["_reme_backend_factory"] = lambda resolved, **kw: FakeRemeBackend(
        resolved, **kw
    )
    config["reme_file_sha256"] = "a" * 64
    config["reme_config_digest"] = "sha256:" + "b" * 64
    shipped = runner.load_config(ROOT / "configs" / "scenarios" / "all-reme.json")
    config["reme"] = dict(shipped["reme"])
    runner.validate_config(config)

    captured: dict[str, list] = {"agent": [], "server": [], "gateway": []}
    real_create = runner.create_chat_provider
    real_make_server = runner._make_reme_server

    def capturing_create(*args, **kwargs):
        captured["agent"].append(kwargs.get("quota_limiter"))
        return real_create(*args, **kwargs)

    def capturing_make_server(*args, **kwargs):
        captured["server"].append(kwargs.get("limiter"))
        captured["gateway"].append(kwargs.get("gateway"))
        return real_make_server(*args, **kwargs)

    monkeypatch.setattr(runner, "create_chat_provider", capturing_create)
    monkeypatch.setattr(runner, "_make_reme_server", capturing_make_server)

    runner.run(config)

    assert captured["agent"], "agent provider factory was never called"
    assert captured["server"], "reme shard server factory was never called"
    shared = captured["agent"][0]
    assert shared is not None and shared.enabled is True
    assert all(item is shared for item in captured["agent"])
    assert all(item is shared for item in captured["server"])
    # Offline: no gateway is started or passed to shard servers.
    assert captured["gateway"] and all(item is None for item in captured["gateway"])
    assert not (tmp_path / config["name"] / "provider_proxy").exists()

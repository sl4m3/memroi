"""Parallel probe execution (``workers`` > 1) in the session runner.

Sequential default (workers=1) byte-identity is covered by the golden
stage0 tests; here we pin the parallel contract: every probe runs exactly
once, traces stay in job order, the shared BudgetGuard cap holds under
concurrency, and mem0 extraction counters aggregate across workers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import mem0_oss_backend as mob  # noqa: E402
from harness import session_action_baselines as sab  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

CONFIG = ROOT / "configs" / "scenarios" / "mini.json"


def config_for(tmp_path: Path, **overrides: object) -> dict:
    config = runner.load_config(CONFIG)
    # The shipped mini.json is a live all-arms config; these tests drive
    # the offline recording-mock contour, so trim it back to the legacy
    # offline base in memory (callers override arms/workers as needed).
    config.update(
        mode="offline",
        provider="recording_mock",
        allow_live=False,
        name="mini-session-actions",
        arms=list(runner.LEGACY_ARMS),
        workers=1,
        generation_concurrency=None,
        budget_cap_usd=0.0,
        judge_enabled=False,
    )
    config.pop("_mem0_config", None)
    config.pop("_ledgermind_config", None)
    config["mem0_file"] = None
    config["mem0_file_sha256"] = ""
    config["mem0_config_digest"] = ""
    config["mem0ai_version"] = ""
    config["mem0"] = {}
    config["ledgermind_file"] = None
    config["ledgermind_file_sha256"] = ""
    config["ledgermind_config_digest"] = ""
    config["ledgermind_hook_sha256"] = ""
    config["ledgermind_core_sha256"] = ""
    config["ledgermind"] = {}
    config.pop("_reme_config", None)
    config["reme_file"] = None
    config["reme_file_sha256"] = ""
    config["reme_config_digest"] = ""
    config["reme"] = {}
    config["out_dir"] = str(tmp_path)
    config.update(overrides)
    runner.validate_config(config)
    return config


def read_bundle(out_dir: Path, name: str, arm: str) -> dict:
    bundle = out_dir / name / arm
    return {
        "dir": bundle,
        "manifest": json.loads((bundle / "manifest.json").read_text(encoding="utf-8")),
        "metrics": json.loads((bundle / "metrics.json").read_text(encoding="utf-8")),
        "probes": [
            json.loads(line)
            for line in (bundle / "probes.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ],
        "calls": [
            json.loads(line)
            for line in (bundle / "calls.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ],
    }


def test_workers_default_is_one_and_validated():
    assert runner.DEFAULTS["workers"] == 1
    config = runner.load_config(CONFIG)
    config["workers"] = 0
    with pytest.raises(sab.SessionActionError):
        runner.validate_config(config)


def test_workers2_each_probe_once_in_job_order(tmp_path):
    arms = ["no_memory", "sqlite_fts5"]
    config = config_for(tmp_path, workers=2, arms=arms)
    summary = runner.run(config)
    assert [item["arm"] for item in summary["arms"]] == arms
    for arm in arms:
        bundle = read_bundle(tmp_path, config["name"], arm)
        assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
        assert [row["probe_id"] for row in bundle["probes"]] == ["P1", "P2", "P3"]
        assert bundle["metrics"]["probes_total"] == 3
        assert bundle["metrics"]["provider_calls"] == len(bundle["calls"])


def test_workers2_traces_match_workers1(tmp_path):
    arms = ["no_memory", "sqlite_fts5"]
    seq_dir, par_dir = tmp_path / "seq", tmp_path / "par"
    seq_config = config_for(seq_dir, workers=1, arms=arms)
    par_config = config_for(par_dir, workers=2, arms=arms)
    runner.run(seq_config)
    runner.run(par_config)
    for arm in arms:
        seq = read_bundle(seq_dir, seq_config["name"], arm)
        par = read_bundle(par_dir, par_config["name"], arm)

        def signature(bundle):
            return [
                (
                    row["probe_id"],
                    row["status"],
                    row["memory_injected_item_count"],
                    row["memory_injection_tokens"],
                    row["evaluation"]["success"],
                    row["evaluation"]["correct_field_count"],
                )
                for row in bundle["probes"]
            ]

        assert signature(par) == signature(seq)
        assert par["metrics"]["probes_passed"] == seq["metrics"]["probes_passed"]
        assert par["metrics"]["fields_correct"] == seq["metrics"]["fields_correct"]
        assert len(par["calls"]) == len(seq["calls"])


def test_workers2_guard_cap_never_exceeded(tmp_path):
    config = config_for(tmp_path, workers=2, arms=["no_memory"], max_calls=2)
    runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "no_memory")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    assert [row["probe_id"] for row in bundle["probes"]] == ["P1", "P2", "P3"]
    guard = bundle["metrics"]["budget_guard"]
    assert guard["max_calls"] == 2
    assert guard["calls"] <= 2
    assert bundle["metrics"]["provider_calls"] == len(bundle["calls"])


def _valid_raw() -> dict:
    return {
        "schema_version": 1,
        "llm": {
            "provider": "openai",
            "model": "muse-ember-1.1",
            "base_url": None,
            "temperature": 0.0,
            "api_key_env": "TEST_LLM_KEY",
            "api_key_token_file": None,
        },
        "embedder": {
            "provider": "openai",
            "base_url": "http://127.0.0.1:8766/v1",
            "model": "test-embed",
            "dimensions": 4,
            "api_key_env": None,
            "api_key_token_file": None,
        },
        "reranker": {"mode": "off", "base_url": None, "model": None},
        "vector_store": {
            "provider": "qdrant",
            "collection_name": "memroi_test",
            "path": None,
        },
        "history_db_path": None,
        "ingest": {
            "rounds_per_add": 1,
            "max_messages_per_add": None,
            "max_rendered_benchmark_tokens_per_add": 3500,
        },
        "limits": {
            "max_add_calls_per_family": 240,
            "max_add_calls_per_run": 2000,
            "timeout_s": 300,
            "add_max_retries": 0,
            "search_max_retries": 2,
        },
    }


class _FakeMemory:
    def __init__(self) -> None:
        self.add_calls = 0
        self.search_calls = 0

    def add(self, messages, **kwargs):
        self.add_calls += 1
        return {"results": []}

    def search(self, query, **kwargs):
        self.search_calls += 1
        return {"results": [{"memory": "parallel fact"}]}

    def close(self) -> None:
        pass


def test_workers2_mem0_extraction_aggregates(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY", "sk-test")
    resolved = mob.validate_mem0_config(
        _valid_raw(), run_base_url="https://api.meta.ai/v1"
    )
    config = config_for(
        tmp_path,
        workers=2,
        arms=["mem0_oss"],
        _mem0_config=resolved,
        _mem0_memory_factory=lambda _cfg: _FakeMemory(),
    )
    runner.run(config)
    bundle = read_bundle(tmp_path, config["name"], "mem0_oss")
    assert sab.verify_action_bundle(bundle["dir"])["ok"] is True
    assert [row["probe_id"] for row in bundle["probes"]] == ["P1", "P2", "P3"]
    assert all(row["status"] != "memory_error" for row in bundle["probes"])
    extraction = bundle["metrics"]["memory_extraction"]
    # Continuous family path (mini LF): each of the family's 6 rounds is
    # submitted exactly once (old per-probe path added 3+6+6=15), and
    # each of the 3 probes searches once.
    assert extraction["add_calls"] == 6
    assert extraction["planner_segments_submitted"] == 6
    assert extraction["search_calls"] == 3
    assert extraction["cap_exceeded_probes"] == []

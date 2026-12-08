"""Offline integration tests for the plain session-baselines runner."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_plain_baselines import (  # noqa: E402
    VALID_ARMS,
    build_jobs,
    run,
    verify_plain_bundle,
)
from tools.run_session_baselines_plain import load_config  # noqa: E402

CONFIG = ROOT / "examples/session-baselines-plain/mini.json"
REAL = ROOT / "data/memory-lifecycle-2026-11-22"
BUNDLE_FILES = ("manifest.json", "metrics.json", "probes.jsonl", "calls.jsonl")
FROZEN_HASHES = {
    "data/memory-lifecycle-2026-11-22/corpus.json": "08629003dc847e3fa749beb110077c85f429bbf5d04425dfec7ece33c35c919f",
    "data/memory-lifecycle-2026-11-22/sessions.json": "5d0bcfde43c850e517f54db7c23ac452e61b880519abaebfe9806f65a8d1a1e3",
    "data/memory-lifecycle-2026-11-22/rubric.json": "fca313eb818bbe522c59572ed353d4d49fced7176911a6900bf0b2c033169fc7",
    "examples/mini-15-rounds/corpus.json": "6d924078283abc1c8eea3f7bc0d905b617c4dfce0e8e216508809664912477e5",
    "examples/mini-15-rounds/sessions.json": "fcb902fdda8d123c53665bb78e8dafc581c16a6070badcbaeb112e15d018eb1f",
    "examples/mini-15-rounds/rubric.json": "3f037886bdc7af5c1f146be15edaa89bf2b788fdadfa7311759557c313605859",
}


def config_for(tmp_path: Path, **overrides: object) -> dict:
    config = load_config(CONFIG)
    config["out_dir"] = str(tmp_path)
    config.update(overrides)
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
            .split("\n")
            if line.strip()
        ],
        "calls": [
            json.loads(line)
            for line in (bundle / "calls.jsonl").read_text(encoding="utf-8").split("\n")
            if line.strip()
        ],
    }


def test_plain_config_defaults_and_preset_contract() -> None:
    config = load_config(CONFIG)
    assert config["arms"] == list(VALID_ARMS)
    assert config["mode"] == "offline"
    assert config["provider"] == "recording_mock"
    assert config["context_budget_tokens"] == 1_000_000
    assert config["memory_injection_budget_tokens"] == 4096
    assert config["top_k"] == 8
    assert config["max_calls"] == 9
    assert "max_actions" not in json.loads(CONFIG.read_text(encoding="utf-8"))


def test_offline_mini_bundles_have_protocol_and_injection_counts(
    tmp_path: Path, monkeypatch
) -> None:
    def forbidden_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("offline run attempted a network call")

    monkeypatch.setattr("urllib.request.urlopen", forbidden_network)
    config = config_for(tmp_path)
    summary = run(config)
    assert summary["protocol"] == "plain" and summary["self_test"] is True
    for arm in VALID_ARMS:
        bundle = read_bundle(tmp_path, config["name"], arm)
        assert all((bundle["dir"] / name).is_file() for name in BUNDLE_FILES)
        assert verify_plain_bundle(bundle["dir"])["ok"] is True
        assert bundle["manifest"]["protocol"] == "plain"
        assert bundle["manifest"]["session_schema_version"] == 3
        assert bundle["manifest"]["prompt_policy"] == "reduced_v1"
        assert bundle["metrics"]["protocol"] == "plain"
        assert bundle["metrics"]["probes_total"] == 3
        assert len(bundle["calls"]) == 3
        assert all(call["step"] == 1 for call in bundle["calls"])
        assert all(
            len(probe["steps"]) == 1 and probe["steps"][0]["step"] == 1
            for probe in bundle["probes"]
        )
    counts = {
        arm: [
            probe["memory_injected_item_count"]
            for probe in read_bundle(tmp_path, config["name"], arm)["probes"]
        ]
        for arm in VALID_ARMS
    }
    assert counts["no_memory"] == [0, 0, 0]
    assert counts["raw_history"] == [12, 23, 23]
    assert counts["sqlite_fts5"] == [8, 8, 8]
    roles = [
        [
            message["role"]
            for message in read_bundle(tmp_path, config["name"], arm)["probes"][0][
                "conversation"
            ]
        ]
        for arm in VALID_ARMS
    ]
    assert roles[0] == ["system", "user"]
    assert roles[2] == ["system", "developer", "user"]
    assert roles[1][0] == "system" and roles[1][-1] == "user"
    assert (
        "developer" in roles[2]
        and "developer" not in roles[0]
        and "developer" not in roles[1]
    )
    assert roles[1].count("user") >= 2


def test_plain_calls_carry_reduction_and_no_gold_keys(tmp_path: Path) -> None:
    config = config_for(tmp_path, arms=["no_memory"])
    run(config)
    bundle = read_bundle(tmp_path, config["name"], "no_memory")
    for call in bundle["calls"]:
        reduction = call["prompt_reduction"]
        assert reduction["reducer_version"] == "reduced_v1"
        assert reduction["removed"] == []
        assert call["messages"][-1]["content"] == reduction["text"]
        assert call["response_format"] is None
    for key in ("expected", "forbidden", "accepted", "rubric_ref"):
        assert key not in json.dumps(bundle["calls"], ensure_ascii=False)


def test_plain_real_reducer_is_visible_in_calls(tmp_path: Path) -> None:
    config = config_for(
        tmp_path,
        sessions=str(REAL / "sessions.json"),
        rubric=str(REAL / "rubric.json"),
        corpus=str(REAL / "corpus.json"),
        arms=["no_memory"],
        max_calls=24,
    )
    jobs, _ = build_jobs(config)
    assert len(jobs) == 24
    run(config)
    bundle = read_bundle(tmp_path, config["name"], "no_memory")
    assert verify_plain_bundle(bundle["dir"])["ok"] is True
    assert len(bundle["calls"]) == 24
    for call in bundle["calls"]:
        kinds = {item["kind"] for item in call["prompt_reduction"]["removed"]}
        assert kinds == {
            "action_scaffolding_sentence",
            "initial_observation",
            "available_actions_block",
        }
        assert "through its action" not in call["messages"][-1]["content"]
        assert "Available actions" not in call["messages"][-1]["content"]
        assert "Response fields" in call["messages"][-1]["content"]


def test_plain_context_overflow_is_visible_without_calls(tmp_path: Path) -> None:
    config = config_for(tmp_path, arms=["raw_history"], context_budget_tokens=1)
    run(config)
    bundle = read_bundle(tmp_path, config["name"], "raw_history")
    assert len(bundle["probes"]) == 3
    assert all(probe["status"] == "context_overflow" for probe in bundle["probes"])
    assert bundle["calls"] == []
    assert bundle["metrics"]["context_overflow_count"] == 3


def test_plain_provider_error_is_isolated(tmp_path: Path) -> None:
    config = config_for(tmp_path, arms=["no_memory"], mock_reject_probe_ids=["P2"])
    summary = run(config)
    bundle = read_bundle(tmp_path, config["name"], "no_memory")
    by_id = {probe["probe_id"]: probe for probe in bundle["probes"]}
    assert by_id["P2"]["status"] == "provider_error"
    assert by_id["P1"]["status"] == "completed"
    assert summary["arms"][0]["verification"]["ok"] is True


def test_plain_two_offline_runs_are_byte_identical(tmp_path: Path) -> None:
    first, second = tmp_path / "one", tmp_path / "two"
    run(config_for(first))
    run(config_for(second))
    for arm in VALID_ARMS:
        left = first / "mini-session-plain" / arm
        right = second / "mini-session-plain" / arm
        for name in BUNDLE_FILES:
            assert (left / name).read_bytes() == (right / name).read_bytes()


def test_plain_frozen_data_hashes_match_plan() -> None:
    for relative, expected in FROZEN_HASHES.items():
        actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        assert actual == expected, relative

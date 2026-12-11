"""Repeated runs and pass^k reliability."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import run_session_baselines as runner

sys.path.insert(0, str(ROOT / "tests"))
from test_hooks import MINI_CONFIG, _offline_in_memory

from harness import repeat_metrics as rm
from harness import session_action_baselines as sab


def test_estimators_match_closed_forms():
    assert rm.pass_hat_k(4, 4, 4) == 1.0
    assert rm.pass_hat_k(4, 3, 4) == 0.0
    assert rm.pass_hat_k(4, 2, 1) == 0.5
    assert rm.pass_hat_k(4, 3, 2) == pytest.approx(3 / 6)
    assert rm.pass_at_k(4, 1, 4) == 1.0
    assert rm.pass_at_k(4, 0, 2) == 0.0
    assert rm.pass_at_k(4, 1, 2) == pytest.approx(1 - 3 / 6)
    with pytest.raises(ValueError):
        rm.pass_hat_k(2, 1, 3)


def test_summary_separates_reliable_from_lucky():
    trials = [
        {"a": True, "b": True, "c": False},
        {"a": True, "b": False, "c": False},
        {"a": True, "b": True, "c": False},
    ]
    summary = rm.summarize(trials)
    assert summary["trials"] == 3 and summary["probes"] == 3
    assert summary["pass_hat_k"]["1"] == pytest.approx((1 + 2 / 3 + 0) / 3, abs=1e-4)
    assert summary["pass_hat_k"]["3"] == pytest.approx(1 / 3, abs=1e-4)
    assert summary["pass_at_k"]["3"] == pytest.approx(2 / 3, abs=1e-4)
    assert summary["always_pass"] == 1 and summary["never_pass"] == 1
    assert summary["flaky"] == ["b"]
    assert summary["pass_rate_stdev"] > 0


def test_summary_rejects_mismatched_probe_sets():
    with pytest.raises(ValueError):
        rm.summarize([{"a": True}, {"b": True}])


def test_literal_outcome_is_read_when_present(tmp_path):
    rows = [
        {"probe_id": "p1", "evaluation": {"success": True, "literal": {"success": False}}},
        {"probe_id": "p2", "evaluation": {"success": True}},
    ]
    (tmp_path / "probes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
    )
    assert rm.probe_outcomes(tmp_path) == {"p1": True, "p2": True}
    assert rm.probe_outcomes(tmp_path, literal=True) == {"p1": False, "p2": True}


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "2"])
def test_repeats_must_be_positive_integer(tmp_path, value):
    scenario = {
        "schema_version": 1,
        "name": "repeats-test",
        "out_dir": str(tmp_path / "out"),
        "corpus": str(ROOT / "examples/mini-15-rounds/corpus.json"),
        "sessions": str(ROOT / "examples/mini-15-rounds/sessions.json"),
        "rubric": str(ROOT / "examples/mini-15-rounds/rubric.json"),
        "mode": "offline",
        "provider": "recording_mock",
        "arms": ["no_memory"],
        "repeats": value,
    }
    path = tmp_path / "scenario.json"
    path.write_text(json.dumps(scenario), encoding="utf-8")
    with pytest.raises(sab.SessionActionError, match="repeats"):
        runner.load_config(path)


def test_repeated_offline_run_writes_each_repeat_and_a_report(tmp_path):
    config = _offline_in_memory(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["no_memory"]
    config["repeats"] = 2
    summary = runner.run_repeated(config)
    assert summary["repeats"] == 2
    for index in (1, 2):
        bundle = tmp_path / f"{config['name']}-rep{index}" / "no_memory"
        assert sab.verify_action_bundle(bundle)["ok"] is True
    report = json.loads(Path(summary["repeat_report"]).read_text(encoding="utf-8"))
    judged = report["arms"]["no_memory"]["judged"]
    assert judged["trials"] == 2
    assert set(judged["pass_hat_k"]) == {"1", "2"}
    assert summary["reliability"]["no_memory"] == judged


def test_single_repeat_is_a_plain_run(tmp_path):
    config = _offline_in_memory(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path)
    config["arms"] = ["no_memory"]
    summary = runner.run_repeated(config)
    assert "repeats" not in summary
    assert (tmp_path / config["name"] / "no_memory" / "probes.jsonl").exists()

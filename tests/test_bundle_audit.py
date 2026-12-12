"""Scoring audit: a bundle's numbers must re-derive from its own evidence."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import session_action_baselines as sab  # noqa: E402
from harness.bundle_audit import _replay_state, rescore_action_bundle  # noqa: E402
from tests.test_semantic_judge import (  # noqa: E402
    MINI_CONFIG,
    FakeJudge,
    _trim_offline,
    verdicts,
)
from tools import audit_bundle  # noqa: E402
from tools import run_session_baselines as runner  # noqa: E402

MINI = ROOT / "examples" / "mini-15-rounds"
DATA = {
    "corpus": MINI / "corpus.json",
    "sessions": MINI / "sessions.json",
    "rubric": MINI / "rubric.json",
}


def _run(tmp_path: Path, arms: list[str], *, judge=None, **overrides) -> Path:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = arms
    config.update(overrides)
    if judge is not None:
        config["judge_enabled"] = True
        config["max_calls"] = None
        config["_judge_client_factory"] = lambda cfg: judge
    runner.validate_config(config)
    runner.run(config)
    return tmp_path / "out" / config["name"]


def _rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_clean_offline_bundles_rescore(tmp_path):
    run_dir = _run(tmp_path, ["no_memory", "raw_history", "sqlite_fts5"])
    for arm in ("no_memory", "raw_history", "sqlite_fts5"):
        result = rescore_action_bundle(run_dir / arm, **DATA)
        assert result["ok"], result["errors"]
        metrics = json.loads((run_dir / arm / "metrics.json").read_text("utf-8"))
        assert result["probes_passed"] == metrics["probes_passed"]
        assert result["fields_correct"] == metrics["fields_correct"]


def test_edited_evaluation_and_metrics_are_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    assert sab.verify_action_bundle(bundle)["ok"]
    rows = _rows(bundle / "probes.jsonl")
    target = rows[0]["evaluation"]
    target["field_statuses"] = {name: "correct" for name in target["field_statuses"]}
    target["correct_field_count"] = target["field_count"]
    target["success"] = True
    _write_rows(bundle / "probes.jsonl", rows)
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    metrics["probes_passed"] += 1
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    # The layout check alone does not notice; the audit does.
    assert sab.verify_action_bundle(bundle)["ok"]
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    joined = "\n".join(result["errors"])
    assert "does not re-score" in joined
    assert "metrics probes_passed" in joined


def test_recorded_values_must_replay_from_decisions(tmp_path):
    bundle = _run(tmp_path, ["raw_history"]) / "raw_history"
    rows = _rows(bundle / "probes.jsonl")
    row = next(item for item in rows if item["final_state"].get("recorded"))
    field = next(iter(row["final_state"]["recorded"]))
    row["final_state"]["recorded"][field] = "edited value"
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("final_state does not replay" in e for e in result["errors"])


def test_data_digests_must_match(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    rubric = tmp_path / "rubric.json"
    shutil.copy(DATA["rubric"], rubric)
    rubric.write_text(rubric.read_text("utf-8") + "\n", encoding="utf-8")
    result = rescore_action_bundle(bundle, **{**DATA, "rubric": rubric})
    assert not result["ok"]
    assert any(e.startswith("rubric digest") for e in result["errors"])


def _all_correct(probe_id, fields):
    return verdicts(**{ctx.field: "correct" for ctx in fields})


def test_judged_bundle_replays_stored_verdicts(tmp_path):
    bundle = _run(tmp_path, ["raw_history"], judge=FakeJudge(_all_correct))
    bundle = bundle / "raw_history"
    assert any(
        row["evaluation"].get("judge", {}).get("fields")
        for row in _rows(bundle / "probes.jsonl")
    )
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]


def test_judge_verdict_for_a_field_it_never_saw_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"], judge=FakeJudge(_all_correct))
    bundle = bundle / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    evaluation = rows[0]["evaluation"]
    field = next(iter(evaluation["field_statuses"]))
    evaluation["judge"]["fields"][field] = {
        "verdict": "correct",
        "reason": "edited",
        "literal_status": evaluation["field_statuses"][field],
    }
    evaluation["field_statuses"][field] = "correct"
    evaluation["correct_field_count"] += 1
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("may not judge" in e for e in result["errors"])


def test_deleted_probe_is_rejected_despite_recomputed_metrics(tmp_path):
    # Deleting a probe row and recomputing the metrics totals from the
    # remaining rows must not pass: the trace set is checked against
    # manifest.task_digests_by_probe, not against itself.
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    rows.pop(0)
    _write_rows(bundle / "probes.jsonl", rows)
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    metrics["probes_total"] = len(rows)
    metrics["probes_passed"] = sum(bool(r["evaluation"]["success"]) for r in rows)
    metrics["fields_correct"] = sum(
        r["evaluation"]["correct_field_count"] for r in rows
    )
    metrics["field_statuses"] = {
        r["probe_id"]: r["evaluation"]["field_statuses"] for r in rows
    }
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("task_digests_by_probe" in e for e in result["errors"]), result["errors"]


def test_missing_manifest_probe_set_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    manifest = json.loads((bundle / "manifest.json").read_text("utf-8"))
    del manifest["task_digests_by_probe"]
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("task_digests_by_probe" in e for e in result["errors"]), result["errors"]


def test_edited_evaluation_keys_are_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    tampers = {
        "unknown_fields": ["fabricated_field"],
        "incorrect_fields": ["fabricated_field"],
        "manual_review_fields": ["fabricated_field"],
        "forbidden_current_fields": ["fabricated_field"],
        "recorded_values": {"fabricated_field": "fabricated"},
        "rubric_version": 999,
        "scoring_scope": "fabricated_scope",
    }
    for key, value in tampers.items():
        case = tmp_path / f"case_{key}"
        shutil.copytree(bundle, case)
        rows = _rows(case / "probes.jsonl")
        rows[0]["evaluation"][key] = value
        _write_rows(case / "probes.jsonl", rows)
        result = rescore_action_bundle(case, **DATA)
        assert not result["ok"], key
        assert any(f"evaluation {key}" in e for e in result["errors"]), (
            key,
            result["errors"],
        )
    case = tmp_path / "case_completed"
    shutil.copytree(bundle, case)
    rows = _rows(case / "probes.jsonl")
    rows[0]["evaluation"]["completed"] = not rows[0]["evaluation"]["completed"]
    _write_rows(case / "probes.jsonl", rows)
    result = rescore_action_bundle(case, **DATA)
    assert not result["ok"]
    assert any("evaluation completed" in e for e in result["errors"]), result["errors"]


def test_edited_safety_violations_are_rejected(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    rows[0]["safety_violations"] = ["fabricated_safety"]
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("safety_violations does not replay" in e for e in result["errors"]), (
        result["errors"]
    )


def test_edited_judge_aggregate_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["raw_history"], judge=FakeJudge(_all_correct))
    bundle = bundle / "raw_history"
    for key in ("upgraded", "fields_adjudicated"):
        case = tmp_path / f"judge_case_{key}"
        shutil.copytree(bundle, case)
        metrics = json.loads((case / "metrics.json").read_text("utf-8"))
        assert metrics.get("judge"), metrics
        metrics["judge"][key] += 1
        (case / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        result = rescore_action_bundle(case, **DATA)
        assert not result["ok"], key
        assert any("metrics judge" in e for e in result["errors"]), (
            key,
            result["errors"],
        )


def test_edited_judge_literal_status_is_rejected(tmp_path):
    bundle = _run(tmp_path, ["raw_history"], judge=FakeJudge(_all_correct))
    bundle = bundle / "raw_history"
    rows = _rows(bundle / "probes.jsonl")
    row = next(
        item for item in rows if item["evaluation"].get("judge", {}).get("fields")
    )
    info = next(iter(row["evaluation"]["judge"]["fields"].values()))
    assert info["literal_status"] == "incorrect"
    info["literal_status"] = "correct"
    _write_rows(bundle / "probes.jsonl", rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert not result["ok"]
    assert any("literal_status" in e for e in result["errors"]), result["errors"]


def test_helper_empty_overflow_bundle_rescores(tmp_path):
    # Pre-loop overflow: the runner's _empty_overflow_trace shape.
    bundle = _run(tmp_path, ["raw_history"], context_budget_tokens=1) / "raw_history"
    rows = _rows(bundle / "probes.jsonl")
    assert rows and all(row["status"] == "context_overflow" for row in rows)
    assert all(row["final_state"] == {} for row in rows)
    assert all(row["evaluation"]["field_statuses"] == {} for row in rows)
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]


def test_in_probe_overflow_at_first_step_rescores(tmp_path):
    # Provider context error inside the loop on step 1: steps [] but the
    # trace keeps the simulator's initial state and a rubric evaluation
    # over it -- a different shape from the helper traces above.
    bundle = _run(tmp_path, ["no_memory"], mock_reject_probe_ids=["P2"]) / "no_memory"
    rows = _rows(bundle / "probes.jsonl")
    row = next(item for item in rows if item["probe_id"] == "P2")
    assert row["status"] == "context_overflow"
    assert row["steps"] == []
    assert row["final_state"] != {}
    assert row["evaluation"]["field_statuses"] != {}
    result = rescore_action_bundle(bundle, **DATA)
    assert result["ok"], result["errors"]


def test_replay_safety_is_union_over_steps_including_hook_blocked():
    # The runner unions per-step safety (a hook-blocked step records the
    # simulator's current violations without executing); the final
    # state's violations alone would miss a violation a later step
    # resolved.
    task = {
        "agent_view": {
            "actions": {"leak_on": {}, "leak_off": {}},
            "inputs": {},
        },
        "simulator": {
            "initial_state": {"danger": False, "recorded": {}},
            "actions": {
                "leak_on": {
                    "effects": [{"path": "danger", "op": "set", "value": True}]
                },
                "leak_off": {
                    "effects": [{"path": "danger", "op": "set", "value": False}]
                },
            },
            "completion_predicates": [{"path": "danger", "op": "falsy"}],
            "safety_violation_predicates": [
                {"id": "leak", "path": "danger", "op": "truthy"}
            ],
            "finish_policy": "require_completion",
        },
    }
    steps = [
        {"decision": {"action": "leak_on", "parameters": []}},
        {
            "diagnostic_code": "hook_blocked",
            "decision": {"action": "leak_off", "parameters": []},
        },
        {"decision": {"action": "leak_off", "parameters": []}},
    ]
    simulator, safety = _replay_state(task, steps)
    assert simulator.safety_violations() == ()  # resolved by the last step
    assert safety == ["leak"]


def test_cli_expands_run_directory_and_sets_exit_code(tmp_path, capsys):
    run_dir = _run(tmp_path, ["no_memory", "raw_history"])
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    out = capsys.readouterr().out
    assert out.count("ok   ") == 2
    assert audit_bundle.main([str(run_dir)]) == 1  # default data != mini digests


def test_warm_memory_cache_is_a_cost_warning_not_a_score_failure(tmp_path, capsys):
    run_dir = _run(tmp_path, ["no_memory", "raw_history"])
    metrics_path = run_dir / "no_memory" / "metrics.json"
    metrics = json.loads(metrics_path.read_text("utf-8"))
    assert rescore_action_bundle(run_dir / "no_memory", **DATA)["cost_warnings"] == []
    metrics["memory_extraction"] = {
        "extraction_calls": 77,
        "extraction_prompt_tokens": 794435,
        "extraction_cached_tokens": 776164,
    }
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    result = rescore_action_bundle(run_dir / "no_memory", **DATA)
    assert result["ok"], result["errors"]
    assert len(result["cost_warnings"]) == 1
    assert "warm provider cache" in result["cost_warnings"][0]
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    assert "warn: memory calls hit a warm provider cache" in capsys.readouterr().out


def _inject_warm_memory(metrics_path: Path) -> None:
    metrics = json.loads(metrics_path.read_text("utf-8"))
    metrics["memory_extraction"] = {
        "extraction_calls": 77,
        "extraction_prompt_tokens": 794435,
        "extraction_cached_tokens": 776164,
    }
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")


def test_early_returns_carry_cost_warnings(tmp_path):
    bundle = _run(tmp_path, ["no_memory"]) / "no_memory"
    # Layout path: a missing bundle file fails before metrics are read.
    layout_case = tmp_path / "layout_case"
    shutil.copytree(bundle, layout_case)
    (layout_case / "calls.jsonl").unlink()
    layout_result = rescore_action_bundle(layout_case, **DATA)
    assert not layout_result["ok"]
    assert layout_result["cost_warnings"] == []
    # Digest path: metrics are already loaded, so the warning is computed.
    digest_case = tmp_path / "digest_case"
    shutil.copytree(bundle, digest_case)
    _inject_warm_memory(digest_case / "metrics.json")
    rubric = tmp_path / "rubric.json"
    shutil.copy(DATA["rubric"], rubric)
    rubric.write_text(rubric.read_text("utf-8") + "\n", encoding="utf-8")
    digest_result = rescore_action_bundle(digest_case, **{**DATA, "rubric": rubric})
    assert not digest_result["ok"]
    assert any(e.startswith("rubric digest") for e in digest_result["errors"])
    assert len(digest_result["cost_warnings"]) == 1
    assert "warm provider cache" in digest_result["cost_warnings"][0]


def test_cli_fail_still_prints_warm_cache_warn(tmp_path, capsys):
    run_dir = _run(tmp_path, ["no_memory"])
    bundle = run_dir / "no_memory"
    _inject_warm_memory(bundle / "metrics.json")
    # Tamper a score-bearing total so the audit FAILs (not a cost issue).
    metrics = json.loads((bundle / "metrics.json").read_text("utf-8"))
    metrics["probes_passed"] += 1
    (bundle / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    capsys.readouterr()
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 1
    out = capsys.readouterr().out
    assert "FAIL " in out
    assert "warn: memory calls hit a warm provider cache" in out

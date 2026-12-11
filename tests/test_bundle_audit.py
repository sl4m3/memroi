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
from harness.bundle_audit import rescore_action_bundle  # noqa: E402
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


def _run(tmp_path: Path, arms: list[str], *, judge=None) -> Path:
    config = _trim_offline(runner.load_config(MINI_CONFIG))
    config["out_dir"] = str(tmp_path / "out")
    config["arms"] = arms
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


def test_cli_expands_run_directory_and_sets_exit_code(tmp_path, capsys):
    run_dir = _run(tmp_path, ["no_memory", "raw_history"])
    assert audit_bundle.main([str(run_dir), "--data-dir", str(MINI)]) == 0
    out = capsys.readouterr().out
    assert out.count("ok   ") == 2
    assert audit_bundle.main([str(run_dir)]) == 1  # default data != mini digests

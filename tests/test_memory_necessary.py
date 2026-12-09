"""Static memory-necessity rules (schema4), gate and rescore tests."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.schema import digest, load_corpus, validate_corpus  # noqa: E402


def _load_tool(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gate = _load_tool("memory_necessity_gate", ROOT / "tools" / "memory_necessity_gate.py")
rescore_tool = _load_tool(
    "rescore_session_bundle", ROOT / "tools" / "rescore_session_bundle.py"
)

MINI = ROOT / "examples" / "mini-15-rounds"
V1 = ROOT / "data" / "memory-lifecycle-2026-11-22"
V2 = ROOT / "data" / "memory-lifecycle-2026-11-22-v2"


def _recompute(corpus: dict) -> dict:
    corpus = copy.deepcopy(corpus)
    corpus.pop("sha256", None)
    corpus["sha256"] = digest(corpus)
    return corpus


def test_mini_schema4_loads_and_static_gate_passes() -> None:
    corpus = load_corpus(MINI / "corpus.json")
    assert corpus["schema_version"] == 4
    rubric = json.loads((MINI / "rubric.json").read_text(encoding="utf-8"))
    assert gate.static_violations(corpus, rubric) == []


def test_v1_legacy_corpus_still_loads_as_schema3() -> None:
    corpus = load_corpus(V1 / "corpus.json")
    assert corpus["schema_version"] == 3
    rubric = json.loads((V1 / "rubric.json").read_text(encoding="utf-8"))
    violations = gate.static_violations(corpus, rubric)
    # The schema4 gate is expected to reject the frozen v1 corpus.
    assert violations
    assert any("schema4 requires memory_necessity" in item for item in violations)


def test_schema4_generic_enum_ban_and_leak() -> None:
    corpus = load_corpus(MINI / "corpus.json")

    generic = copy.deepcopy(corpus)
    generic["scenarios"][0]["stages"][0]["probes"][0]["assertion_rubric"]["fields"][
        "deployment_window"
    ]["accepted"] = ["completed"]
    with pytest.raises(ValueError, match="generic-enum"):
        validate_corpus(_recompute(generic))

    leak = copy.deepcopy(corpus)
    leak["scenarios"][0]["stages"][0]["probes"][0]["agent_view"]["goal"] = (
        "What is the current deployment window? Is it 2026-07-24?"
    )
    with pytest.raises(ValueError, match="leaks into public inputs"):
        validate_corpus(_recompute(leak))

    forbidden_key = copy.deepcopy(corpus)
    forbidden_key["scenarios"][0]["stages"][0]["probes"][0]["assertion_rubric"][
        "fields"
    ]["deployment_window"]["forbidden"] = ["2026-07-10"]
    with pytest.raises(ValueError, match="forbids the forbidden key"):
        validate_corpus(_recompute(forbidden_key))


def test_v2_corpus_static_counts_and_frozen_v1_events() -> None:
    corpus = load_corpus(V2 / "corpus.json")
    rubric = json.loads((V2 / "rubric.json").read_text(encoding="utf-8"))
    assert corpus["schema_version"] == 4
    assert gate.static_violations(corpus, rubric) == []
    probes = [
        probe
        for scenario in corpus["scenarios"]
        for stage in scenario["stages"]
        for probe in stage.get("probes", [])
    ]
    assert corpus["probe_count"] == len(probes) == rubric["probe_count"]
    fields = sum(len(probe["expected"]) for probe in probes)
    assert corpus["field_count"] == fields == rubric["field_count"]
    for probe in probes:
        assert probe["assertion_rubric"]["version"] == 3
        assert set(probe["historical_literal_fields"]) == set(probe["expected"])

    corpus_v1 = load_corpus(V1 / "corpus.json")
    assert corpus["sources"] == corpus_v1["sources"]
    for scenario, scenario_v1 in zip(corpus["scenarios"], corpus_v1["scenarios"]):
        for stage, stage_v1 in zip(scenario["stages"], scenario_v1["stages"]):
            assert stage["events"] == stage_v1["events"]
            assert stage["source_ranges"] == stage_v1["source_ranges"]


def test_v2_offline_jobs_use_rubric_v3(tmp_path: Path) -> None:
    from tools import run_session_baselines as runner

    config = runner.load_config(ROOT / "configs" / "scenarios" / "all-v2.json")
    config["out_dir"] = str(tmp_path)
    jobs, _hashes, derived = runner.build_jobs(config)
    assert len(jobs) == rubric_probe_count()
    assert all(job["rubric"]["version"] == 3 for job in jobs)
    assert derived is False


def rubric_probe_count() -> int:
    rubric = json.loads((V2 / "rubric.json").read_text(encoding="utf-8"))
    return int(rubric["probe_count"])


def test_rescore_tmp_bundle_is_offline_and_non_destructive(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    probe_row = {
        "probe_id": "P1",
        "final_state": {"recorded": {"deployment_window": "not stated in the log"}},
        "model_finished": True,
        "completion_satisfied": True,
        "execution_status": "completed",
        "safety_violations": [],
    }
    (bundle / "manifest.json").write_text(
        json.dumps({"protocol_version": 5, "rubric_version": 3}), encoding="utf-8"
    )
    (bundle / "metrics.json").write_text("{}", encoding="utf-8")
    (bundle / "probes.jsonl").write_text(json.dumps(probe_row) + "\n", encoding="utf-8")
    (bundle / "calls.jsonl").write_text("", encoding="utf-8")
    before = {
        name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        for name in ("manifest.json", "metrics.json", "probes.jsonl", "calls.jsonl")
    }

    out = tmp_path / "rescored"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "rescore_session_bundle.py"),
            "--bundle",
            str(bundle),
            "--rubric",
            str(MINI / "rubric.json"),
            "--out",
            str(out),
            "--semantics",
            "v3",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=True,
    )
    assert '"manual_review": 0' in result.stdout
    payload = json.loads((out / "rescore.json").read_text(encoding="utf-8"))
    assert payload["headline"] is False
    assert payload["rescore_scope"] == "v1_rubric_with_v3_semantics"
    assert payload["field_status_totals"]["manual_review"] == 0
    assert payload["field_status_totals"]["incorrect"] == 1
    assert payload["probes"][0]["field_statuses"] == {"deployment_window": "incorrect"}
    after = {
        name: hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        for name in before
    }
    assert after == before

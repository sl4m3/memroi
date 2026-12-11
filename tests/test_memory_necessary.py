"""Current-corpus/mini rubric invariants and rescore tests."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import digest_json  # noqa: E402


def _load_tool(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rescore_tool = _load_tool(
    "rescore_session_bundle", ROOT / "tools" / "rescore_session_bundle.py"
)

MINI = ROOT / "examples" / "mini-15-rounds"
CORPUS = ROOT / "data" / "memory-lifecycle-2026-11-22"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _rubric_violations(corpus: dict, rubric: dict) -> list[str]:
    """Rubric-v3 alignment of a corpus+rubric pair (empty == pass)."""

    violations: list[str] = []
    probes: dict[str, dict] = {}
    for scenario in corpus.get("scenarios") or []:
        for stage in scenario.get("stages") or []:
            for probe in stage.get("probes") or []:
                probes[str(probe.get("id"))] = probe
    rubric_probes = {str(row.get("id")): row for row in rubric.get("probes") or []}
    if set(rubric_probes) != set(probes):
        violations.append("rubric probe ids disagree with corpus probes")
    field_total = sum(len(probe.get("expected") or {}) for probe in probes.values())
    if rubric.get("probe_count") != len(probes):
        violations.append(
            f"rubric probe_count {rubric.get('probe_count')!r} != {len(probes)}"
        )
    if rubric.get("field_count") != field_total:
        violations.append(
            f"rubric field_count {rubric.get('field_count')!r} != {field_total}"
        )
    for pid, row in rubric_probes.items():
        corpus_probe = probes.get(pid)
        if corpus_probe is None:
            continue
        if set(row.get("expected") or {}) != set(corpus_probe.get("expected") or {}):
            violations.append(f"{pid}: rubric expected fields disagree with corpus")
        for field, rule in (row.get("fields") or {}).items():
            if not isinstance(rule, dict):
                violations.append(f"{pid}.{field}: rubric rule is not an object")
                continue
            if "forbidden" in rule or "equivalents" in rule:
                violations.append(
                    f"{pid}.{field}: v3 rule carries forbidden/equivalents"
                )
            if rule.get("type") not in {"closed_literal", "quantity", "csv_set"}:
                violations.append(
                    f"{pid}.{field}: non-v3 field type {rule.get('type')!r}"
                )
            accepted = rule.get("accepted") or []
            # Cap raised 4 -> 7 for the approved activation_trigger (5
            # values on R1-P2/R3-P1/R3-P2) and magnetic_target (7 on
            # I2-P2) expansions; the bound stays finite and enforced.
            if not accepted or len(accepted) > 7:
                violations.append(f"{pid}.{field}: accepted count outside 1..7")
            if any(
                " ".join(str(item).split()).casefold() == "unknown" for item in accepted
            ):
                violations.append(f"{pid}.{field}: unknown in accepted")
    return violations


def test_mini_schema4_loads_and_rubric_aligns() -> None:
    corpus = _load_json(MINI / "corpus.json")
    assert corpus["schema_version"] == 4
    rubric = _load_json(MINI / "rubric.json")
    assert _rubric_violations(corpus, rubric) == []


def test_corpus_counts_and_frozen_events() -> None:
    corpus = _load_json(CORPUS / "corpus.json")
    rubric = _load_json(CORPUS / "rubric.json")
    assert corpus["schema_version"] == 4
    assert _rubric_violations(corpus, rubric) == []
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
        assert probe["assertion_rubric"]["version"] == 4
        assert set(probe["historical_literal_fields"]) == set(probe["expected"])

    # Frozen-events invariant: sources/events/source_ranges were verified
    # identical across the superseded v1/v2 corpora and the current corpus
    # before v1/v2 were dropped; pin their digest so the check survives
    # without keeping the superseded files.
    frozen_payload = {
        "sources": corpus["sources"],
        "stages": [
            {"events": stage["events"], "source_ranges": stage["source_ranges"]}
            for scenario in corpus["scenarios"]
            for stage in scenario["stages"]
        ],
    }
    assert (
        digest_json(frozen_payload)
        == "sha256:fb3c9db02369e271fbadb607d257a903a1f918914de056c0fb54039d1343fc86"
    )


def test_offline_jobs_use_rubric_v3(tmp_path: Path) -> None:
    from tools import run_session_baselines as runner

    # The canonical config is the live one; job assembly itself is
    # offline data work, so trim it to the legacy arms/mode in memory.
    config = runner.load_config(ROOT / "configs" / "scenarios" / "all.json")
    config["mode"] = "offline"
    config["provider"] = "recording_mock"
    config["judge_enabled"] = False
    config["arms"] = ["no_memory", "raw_history", "sqlite_fts5"]
    config["out_dir"] = str(tmp_path)
    jobs, _hashes, derived = runner.build_jobs(config)
    assert len(jobs) == rubric_probe_count()
    assert all(job["rubric"]["version"] == 3 for job in jobs)
    assert derived is False


def rubric_probe_count() -> int:
    rubric = json.loads((CORPUS / "rubric.json").read_text(encoding="utf-8"))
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

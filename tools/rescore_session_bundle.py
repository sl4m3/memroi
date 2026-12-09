#!/usr/bin/env python3
"""Offline rescore of a recorded bundle under rubric-v3 semantics.

Sensitivity analysis only (plan §4.4): reads ``probes.jsonl`` from an existing
bundle, recomputes field statuses with v3 semantics over the supplied rubric
(typically the v1 rubric, whose accepted sets are reused verbatim), and writes
a new ``rescore.json``. The original bundle is never modified, and the result
is marked ``headline: false`` — v1 results are not replaced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import evaluate_action_task, load_json  # noqa: E402


def v3_rubric_for(rubric_probe: dict[str, Any]) -> dict[str, Any]:
    """Build a rubric-v3 scoring rubric from a rubric.json probe entry."""

    expected = rubric_probe.get("expected") or {}
    fields: dict[str, Any] = {}
    for name, spec in (rubric_probe.get("fields") or {}).items():
        spec = spec if isinstance(spec, dict) else {}
        rule: dict[str, Any] = {
            "accepted": [str(v) for v in spec.get("accepted", [])],
        }
        field_type = str(spec.get("type") or "closed_literal")
        if field_type == "closed_value":
            field_type = "closed_literal"
        if field_type == "quantity":
            rule.update(
                type="quantity",
                value=str(expected.get(name, "")),
                unit=str(spec.get("unit", "")),
            )
        else:
            rule["type"] = field_type
        fields[name] = rule
    return {"version": 3, "method": "memory_necessary_literal_v3", "fields": fields}


def rescore_bundle(bundle: Path, rubric_path: Path) -> dict[str, Any]:
    manifest: dict[str, Any] = {}
    manifest_path = bundle / "manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
    rubric = load_json(rubric_path)
    rubric_by_id = {str(row.get("id")): row for row in rubric.get("probes") or []}

    probes: list[dict[str, Any]] = []
    totals = {"correct": 0, "incorrect": 0, "unknown": 0, "manual_review": 0}
    for line in (bundle / "probes.jsonl").read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        probe_id = str(row.get("probe_id") or row.get("task_id") or "")
        rubric_probe = rubric_by_id.get(probe_id)
        if rubric_probe is None:
            raise ValueError(f"rubric has no entry for {probe_id}")
        evaluation = evaluate_action_task(v3_rubric_for(rubric_probe), row)
        for status in evaluation["field_statuses"].values():
            totals[status] = totals.get(status, 0) + 1
        probes.append(
            {
                "probe_id": probe_id,
                "success": evaluation["success"],
                "field_statuses": evaluation["field_statuses"],
                "correct_field_count": evaluation["correct_field_count"],
                "field_count": evaluation["field_count"],
                "incorrect_fields": evaluation["incorrect_fields"],
                "unknown_fields": evaluation["unknown_fields"],
                "recorded_values": evaluation["recorded_values"],
            }
        )
    return {
        "rescore_scope": "v1_rubric_with_v3_semantics",
        "headline": False,
        "bundle": str(bundle),
        "rubric": str(rubric_path),
        "source_protocol_version": manifest.get("protocol_version"),
        "source_rubric_version": manifest.get("rubric_version", 2),
        "probes_rescored": len(probes),
        "probes_passed": sum(row["success"] for row in probes),
        "field_status_totals": totals,
        "probes": probes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--rubric", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--semantics", choices=["v3"], required=True)
    args = parser.parse_args()

    result = rescore_bundle(args.bundle, args.rubric)
    if args.out.suffix == ".json":
        target = args.out
        target.parent.mkdir(parents=True, exist_ok=True)
    else:
        target = args.out / "rescore.json"
        target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "rescore": str(target),
                "probes_rescored": result["probes_rescored"],
                "probes_passed": result["probes_passed"],
                "field_status_totals": result["field_status_totals"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

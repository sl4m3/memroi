#!/usr/bin/env python3
"""Independent second review of the gold labels (blind sheet + agreement).

The shipped gold labels were written by one reviewer. This tool supports a
second, independent person re-deriving them from the recorded sessions:

``export`` writes a CSV with one row per probe field: the probe goal, the
field definition, the decisive source message keys and the history cut-off
size, and an empty ``reviewer_value`` column. Accepted values are NOT in the
sheet, so the review is blind.

``score`` reads the filled sheet and scores every reviewer value with the
benchmark's own deterministic matcher (``classify_v3``) against the rubric.
It prints JSON with the share of reviewer values the rubric accepts and
lists every disagreement for adjudication. Rubric changes that come out of it are made
by hand, in a separate reviewed change.

Usage::

    python3 tools/gold_review.py export --corpus data/.../corpus.json --out review.csv
    python3 tools/gold_review.py score review.csv --rubric data/.../rubric.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import (  # noqa: E402
    classify_v3,
    iter_corpus_probes,
    load_json,
)

SHEET_COLUMNS = (
    "probe_id",
    "field",
    "goal",
    "definition",
    "evidence_sources",
    "history_message_count",
    "reviewer_value",
    "reviewer_note",
)


def export(corpus_path: Path, out: Path) -> int:
    corpus = load_json(corpus_path)
    count = 0
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS)
        writer.writeheader()
        for item in iter_corpus_probes(corpus):
            probe = item.get("probe") or {}
            view = probe.get("agent_view") or {}
            definitions = view.get("field_definitions") or {}
            for field in view.get("response_fields") or []:
                writer.writerow(
                    {
                        "probe_id": str(probe.get("id") or ""),
                        "field": str(field),
                        "goal": str(view.get("goal") or ""),
                        "definition": str(definitions.get(field) or ""),
                        "evidence_sources": " ".join(
                            str(key) for key in probe.get("evidence_sources") or []
                        ),
                        "history_message_count": str(
                            probe.get("history_message_count") or ""
                        ),
                        "reviewer_value": "",
                        "reviewer_note": "",
                    }
                )
                count += 1
    return count


def _rules(rubric: Mapping[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    rules: dict[tuple[str, str], dict[str, Any]] = {}
    for probe in rubric.get("probes") or []:
        for name, spec in (probe.get("fields") or {}).items():
            rules[(str(probe.get("id")), str(name))] = dict(spec or {})
    return rules


def score(sheet: Path, rubric_path: Path) -> dict[str, Any]:
    rules = _rules(load_json(rubric_path))
    outcomes: list[str] = []
    disagreements: list[dict[str, str]] = []
    blank = 0
    missing_rule = 0
    with sheet.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            value = (row.get("reviewer_value") or "").strip()
            if not value:
                blank += 1
                continue
            rule = rules.get((row["probe_id"], row["field"]))
            if rule is None:
                missing_rule += 1
                continue
            status = classify_v3(rule, value)
            outcomes.append(status)
            if status != "correct":
                disagreements.append(
                    {
                        "probe_id": row["probe_id"],
                        "field": row["field"],
                        "reviewer_value": value,
                        "rubric_status": status,
                        "accepted": " | ".join(str(v) for v in rule.get("accepted", [])),
                        "reviewer_note": row.get("reviewer_note") or "",
                    }
                )
    agreed = sum(status == "correct" for status in outcomes)
    return {
        "reviewed_fields": len(outcomes),
        "blank": blank,
        "fields_without_rubric_rule": missing_rule,
        "agreement": round(agreed / len(outcomes), 4) if outcomes else None,
        "disagreements": disagreements,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="write the blind review sheet")
    exp.add_argument("--corpus", type=Path, required=True)
    exp.add_argument("--out", type=Path, required=True)
    sc = sub.add_parser("score", help="score a filled sheet against the rubric")
    sc.add_argument("sheet", type=Path)
    sc.add_argument("--rubric", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        print(json.dumps({"rows": export(args.corpus, args.out), "sheet": str(args.out)}))
        return 0
    print(json.dumps(score(args.sheet, args.rubric), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

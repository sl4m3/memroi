#!/usr/bin/env python3
"""Human audit of semantic-judge verdicts (blind sheet + agreement score).

The judge only ever upgrades a literally ``incorrect`` ``closed_literal``
field to ``correct``. This tool lets a person check those calls without
seeing them first, and publishes how often the person and the judge agree.

``export`` reads one or more run bundles (``<out_dir>/<name>/<arm>``) and
writes two CSV files:

* the blind sheet (``--out``): one row per judged field with the recorded
  value, the accepted values and the field definition, plus an empty
  ``human_verdict`` column for ``correct`` / ``incorrect``;
* the key (``--key``): the judge's verdict and reason per row id. Keep it
  away from the reviewer until the sheet is filled in.

``score`` joins a filled sheet with its key and prints JSON with the
confusion counts, raw agreement and Cohen's kappa. Publish that JSON next
to any judged result.

Usage::

    python3 tools/judge_audit.py export runs/all/* --corpus data/.../corpus.json \\
        --rubric data/.../rubric.json --out audit.csv --key audit.key.csv
    python3 tools/judge_audit.py score audit.csv --key audit.key.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_action_baselines import (  # noqa: E402
    iter_corpus_probes,
    load_json,
)

VERDICTS = ("correct", "incorrect")
SHEET_COLUMNS = (
    "row_id",
    "arm",
    "probe_id",
    "field",
    "definition",
    "accepted",
    "recorded",
    "human_verdict",
    "human_note",
)
KEY_COLUMNS = ("row_id", "judge_verdict", "judge_reason", "literal_status")


def _read_probes(bundle: Path) -> list[dict[str, Any]]:
    path = bundle / "probes.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _arm_of(bundle: Path) -> str:
    manifest = bundle / "manifest.json"
    if manifest.exists():
        arm = json.loads(manifest.read_text(encoding="utf-8")).get("arm")
        if isinstance(arm, str) and arm:
            return arm
    return bundle.name


def _definitions(corpus: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for item in iter_corpus_probes(corpus):
        probe = item.get("probe") or {}
        view = probe.get("agent_view") or {}
        result[str(probe.get("id"))] = {
            str(k): str(v) for k, v in (view.get("field_definitions") or {}).items()
        }
    return result


def _accepted(rubric: Mapping[str, Any]) -> dict[str, dict[str, list[str]]]:
    result: dict[str, dict[str, list[str]]] = {}
    for probe in rubric.get("probes") or []:
        fields = probe.get("fields") or {}
        result[str(probe.get("id"))] = {
            str(name): [str(v) for v in (spec or {}).get("accepted", [])]
            for name, spec in fields.items()
        }
    return result


def judged_rows(
    bundles: Iterable[Path],
    *,
    definitions: Mapping[str, Mapping[str, str]],
    accepted: Mapping[str, Mapping[str, Sequence[str]]],
) -> list[dict[str, str]]:
    """Every field the judge returned a verdict on, across bundles."""

    rows: list[dict[str, str]] = []
    for bundle in bundles:
        arm = _arm_of(bundle)
        for probe_row in _read_probes(bundle):
            evaluation = probe_row.get("evaluation") or {}
            judge = evaluation.get("judge")
            if not isinstance(judge, Mapping):
                continue
            probe_id = str(probe_row.get("probe_id") or "")
            row_arm = str(probe_row.get("arm") or arm)
            recorded = evaluation.get("recorded_values") or {}
            for field, info in sorted((judge.get("fields") or {}).items()):
                if not isinstance(info, Mapping):
                    continue
                rows.append(
                    {
                        "arm": row_arm,
                        "probe_id": probe_id,
                        "field": str(field),
                        "definition": definitions.get(probe_id, {}).get(field, ""),
                        "accepted": " | ".join(
                            accepted.get(probe_id, {}).get(field, [])
                        ),
                        "recorded": str(recorded.get(field, "")),
                        "judge_verdict": str(info.get("verdict") or ""),
                        "judge_reason": str(info.get("reason") or ""),
                        "literal_status": str(info.get("literal_status") or ""),
                    }
                )
    return rows


def export(
    bundles: Sequence[Path],
    *,
    corpus_path: Path,
    rubric_path: Path,
    out: Path,
    key: Path,
    seed: int = 0,
) -> int:
    rows = judged_rows(
        bundles,
        definitions=_definitions(load_json(corpus_path)),
        accepted=_accepted(load_json(rubric_path)),
    )
    # Shuffle so the reviewer cannot infer verdicts from arm/probe order.
    random.Random(seed).shuffle(rows)
    for index, row in enumerate(rows, start=1):
        row["row_id"] = f"J{index:04d}"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "human_verdict": "", "human_note": ""})
    with key.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=KEY_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def cohen_kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa for two raters over the binary verdict labels."""

    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    expected = 0.0
    for label in VERDICTS:
        p_a = sum(a == label for a, _ in pairs) / n
        p_b = sum(b == label for _, b in pairs) / n
        expected += p_a * p_b
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def score(sheet: Path, key: Path) -> dict[str, Any]:
    with key.open(encoding="utf-8", newline="") as handle:
        judge = {row["row_id"]: row for row in csv.DictReader(handle)}
    pairs: list[tuple[str, str]] = []
    unlabeled = 0
    disagreements: list[dict[str, str]] = []
    with sheet.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            human = (row.get("human_verdict") or "").strip().casefold()
            if human not in VERDICTS:
                unlabeled += 1
                continue
            verdict = (judge.get(row["row_id"], {}).get("judge_verdict") or "").strip()
            if verdict not in VERDICTS:
                raise SystemExit(f"row {row['row_id']} has no judge verdict in the key")
            pairs.append((human, verdict))
            if human != verdict:
                disagreements.append(
                    {
                        "row_id": row["row_id"],
                        "probe_id": row.get("probe_id", ""),
                        "field": row.get("field", ""),
                        "human": human,
                        "judge": verdict,
                    }
                )
    confusion = {
        f"human_{h}__judge_{j}": sum(1 for a, b in pairs if a == h and b == j)
        for h in VERDICTS
        for j in VERDICTS
    }
    upgrades = [p for p in pairs if p[1] == "correct"]
    kappa = cohen_kappa(pairs)
    return {
        "labeled": len(pairs),
        "unlabeled": unlabeled,
        "agreement": round(sum(a == b for a, b in pairs) / len(pairs), 4)
        if pairs
        else None,
        "cohen_kappa": round(kappa, 4) if kappa is not None else None,
        # Share of the judge's upgrades a person also calls correct: the
        # number that matters, since the judge can only upgrade.
        "upgrade_precision": round(
            sum(a == "correct" for a, _ in upgrades) / len(upgrades), 4
        )
        if upgrades
        else None,
        "confusion": confusion,
        "disagreements": disagreements,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export", help="write the blind sheet and its key")
    exp.add_argument("bundles", nargs="+", type=Path)
    exp.add_argument("--corpus", type=Path, required=True)
    exp.add_argument("--rubric", type=Path, required=True)
    exp.add_argument("--out", type=Path, required=True)
    exp.add_argument("--key", type=Path, required=True)
    exp.add_argument("--seed", type=int, default=0)
    sc = sub.add_parser("score", help="agreement of a filled sheet with its key")
    sc.add_argument("sheet", type=Path)
    sc.add_argument("--key", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        count = export(
            args.bundles,
            corpus_path=args.corpus,
            rubric_path=args.rubric,
            out=args.out,
            key=args.key,
            seed=args.seed,
        )
        print(json.dumps({"rows": count, "sheet": str(args.out), "key": str(args.key)}))
        return 0
    print(json.dumps(score(args.sheet, args.key), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

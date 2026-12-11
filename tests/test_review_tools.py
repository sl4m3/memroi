"""Scaffolding for human checks: judge audit, second gold review, held-out."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import gold_review  # noqa: E402
import heldout_commit  # noqa: E402
import judge_audit  # noqa: E402

REAL = ROOT / "data" / "memory-lifecycle-2026-11-22"


def _bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "run" / "no_memory"
    bundle.mkdir(parents=True)
    rows = [
        {
            "probe_id": "I1-P1",
            "arm": "no_memory",
            "evaluation": {
                "recorded_values": {"diarizer": "nemo diarizer"},
                "judge": {
                    "fields": {
                        "diarizer": {
                            "verdict": "correct",
                            "reason": "same engine",
                            "literal_status": "incorrect",
                        }
                    }
                },
            },
        },
        {"probe_id": "E1-P1", "arm": "no_memory", "evaluation": {}},
    ]
    (bundle / "probes.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return bundle


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_judge_audit_sheet_is_blind_and_key_holds_verdicts(tmp_path):
    sheet, key = tmp_path / "audit.csv", tmp_path / "audit.key.csv"
    count = judge_audit.export(
        [_bundle(tmp_path)],
        corpus_path=REAL / "corpus.json",
        rubric_path=REAL / "rubric.json",
        out=sheet,
        key=key,
    )
    assert count == 1
    (row,) = _read(sheet)
    assert "judge_verdict" not in row and "judge_reason" not in row
    assert row["recorded"] == "nemo diarizer"
    assert "nemo" in row["accepted"].casefold()
    assert row["definition"]
    (key_row,) = _read(key)
    assert key_row["row_id"] == row["row_id"]
    assert key_row["judge_verdict"] == "correct"


def test_judge_audit_score_reports_agreement_and_kappa(tmp_path):
    key = tmp_path / "key.csv"
    sheet = tmp_path / "sheet.csv"
    judge = ["correct", "correct", "incorrect", "correct"]
    human = ["correct", "incorrect", "incorrect", "correct"]
    with key.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=judge_audit.KEY_COLUMNS)
        writer.writeheader()
        for i, verdict in enumerate(judge):
            writer.writerow({"row_id": f"J{i}", "judge_verdict": verdict})
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=judge_audit.SHEET_COLUMNS)
        writer.writeheader()
        for i, verdict in enumerate(human):
            writer.writerow({"row_id": f"J{i}", "human_verdict": verdict})
        writer.writerow({"row_id": "J9", "human_verdict": ""})
    result = judge_audit.score(sheet, key)
    assert result["labeled"] == 4 and result["unlabeled"] == 1
    assert result["agreement"] == 0.75
    assert result["cohen_kappa"] == 0.5
    assert result["upgrade_precision"] == round(2 / 3, 4)
    assert [d["row_id"] for d in result["disagreements"]] == ["J1"]


def test_kappa_edge_cases():
    assert judge_audit.cohen_kappa([]) is None
    assert judge_audit.cohen_kappa([("correct", "correct")] * 3) == 1.0


def test_gold_review_sheet_hides_accepted_values(tmp_path):
    sheet = tmp_path / "review.csv"
    count = gold_review.export(REAL / "corpus.json", sheet)
    rows = _read(sheet)
    assert count == len(rows) == json.loads(
        (REAL / "corpus.json").read_text(encoding="utf-8")
    )["field_count"]
    assert "accepted" not in rows[0] and "expected" not in rows[0]
    assert all(row["goal"] and row["definition"] for row in rows)


def test_gold_review_score_uses_the_benchmark_matcher(tmp_path):
    sheet = tmp_path / "review.csv"
    gold_review.export(REAL / "corpus.json", sheet)
    rows = _read(sheet)
    rubric = json.loads((REAL / "rubric.json").read_text(encoding="utf-8"))
    accepted = {
        (p["id"], name): spec["accepted"][0]
        for p in rubric["probes"]
        for name, spec in p["fields"].items()
    }
    rows[0]["reviewer_value"] = f"`{accepted[(rows[0]['probe_id'], rows[0]['field'])]}`."
    rows[1]["reviewer_value"] = "definitely-not-the-gold-value"
    with sheet.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=gold_review.SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    result = gold_review.score(sheet, REAL / "rubric.json")
    assert result["reviewed_fields"] == 2
    assert result["agreement"] == 0.5
    assert len(result["disagreements"]) == 1
    assert result["disagreements"][0]["field"] == rows[1]["field"]


def test_heldout_commitment_round_trip(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    (private / "corpus.json").write_text('{"probes": []}', encoding="utf-8")
    salt_file = private / "salt.txt"
    salt = heldout_commit.read_or_make_salt(salt_file)
    assert len(salt) >= 32 and salt_file.exists()
    record = heldout_commit.commit([private / "corpus.json"], salt)
    assert salt not in json.dumps(record)
    assert heldout_commit.verify(record, salt, private) == []
    (private / "corpus.json").write_text('{"probes": [1]}', encoding="utf-8")
    assert heldout_commit.verify(record, salt, private) == ["corpus.json: digest differs"]


def test_heldout_rejects_short_salt(tmp_path):
    salt_file = tmp_path / "salt.txt"
    salt_file.write_text("short", encoding="utf-8")
    with pytest.raises(SystemExit):
        heldout_commit.read_or_make_salt(salt_file)

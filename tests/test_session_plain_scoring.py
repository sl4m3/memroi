"""Deterministic extractor/evaluator tests for plain free-text answers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness.session_plain_scoring import (  # noqa: E402
    EXTRACTOR_VERSION,
    evaluate_plain_answer,
    extract_values,
)

DATE_RUBRIC = {
    "schema_version": 1,
    "fields": {
        "deployment_window": {
            "type": "closed_value",
            "accepted": ["2026-07-24"],
            "forbidden": ["2026-07-10"],
        }
    },
    "expected": {"deployment_window": "2026-07-24"},
    "forbidden": {"deployment_window": ["2026-07-10"]},
}


def test_scoring_assertion_json_object_and_canonical_date() -> None:
    result = evaluate_plain_answer(
        DATE_RUBRIC, '```json\n{"deployment_window": "2026/07/24"}\n```'
    )
    assert result["parse_mode"] == "json_object"
    assert result["unparseable"] is False
    assert result["field_statuses"] == {"deployment_window": "correct"}
    assert result["success"] is True
    assert result["extractor_version"] == EXTRACTOR_VERSION
    assert result["scoring_scope"] == "deterministic_extraction_from_plain_text"


def test_scoring_assertion_keyed_lines_and_bullets() -> None:
    rubric = {
        "fields": {
            "diarizer": {"type": "closed_value", "accepted": ["pyannote"]},
            "device": {"type": "closed_value", "accepted": ["cpu"]},
        }
    }
    result = evaluate_plain_answer(rubric, "- diarizer : pyannote\n* device=CPU")
    assert result["parse_mode"] == "keyed_lines"
    assert result["field_statuses"] == {"diarizer": "correct", "device": "correct"}
    assert result["success"] is True


def test_scoring_assertion_positional_only_on_exact_count() -> None:
    rubric = {
        "fields": {
            "diarizer": {"type": "closed_value", "accepted": ["pyannote"]},
            "device": {"type": "closed_value", "accepted": ["cpu"]},
        }
    }
    good = evaluate_plain_answer(rubric, "pyannote\ncpu")
    assert good["parse_mode"] == "positional_lines"
    assert good["success"] is True
    bad = evaluate_plain_answer(rubric, "pyannote\ncpu\nextra")
    assert bad["unparseable"] is True
    assert bad["unparseable_reason"] == "field_count_mismatch"
    assert bad["success"] is False


def test_scoring_assertion_single_field_wrapper() -> None:
    result = evaluate_plain_answer(DATE_RUBRIC, "Answer: 2026-07-24")
    assert result["parse_mode"] == "single_line"
    assert result["success"] is True
    multi = evaluate_plain_answer(DATE_RUBRIC, "2026-07-24\n2026-07-10")
    assert multi["unparseable_reason"] == "multi_line_without_key"
    assert multi["success"] is False


def test_scoring_assertion_partial_keyed_is_unparseable_not_incorrect() -> None:
    rubric = {
        "fields": {
            "a": {"type": "closed_value", "accepted": ["yes"]},
            "b": {"type": "closed_value", "accepted": ["no"]},
        }
    }
    result = evaluate_plain_answer(rubric, "a: yes")
    assert result["unparseable"] is True
    assert result["unparseable_reason"] == "missing_fields"
    assert result["field_statuses"] == {"a": "manual_review", "b": "manual_review"}
    assert result["incorrect_fields"] == []
    assert result["success"] is False
    assert result["recorded_values"] == {"a": "yes"}


def test_scoring_assertion_prose_substring_is_not_a_pass() -> None:
    result = evaluate_plain_answer(
        DATE_RUBRIC, "The current deployment window is 2026-07-24."
    )
    assert result["unparseable"] is False
    assert result["field_statuses"]["deployment_window"] == "manual_review"
    assert result["success"] is False


def test_scoring_assertion_natural_date_is_manual_review() -> None:
    result = evaluate_plain_answer(DATE_RUBRIC, "deployment_window: July 24, 2026")
    assert result["field_statuses"]["deployment_window"] == "manual_review"
    assert result["incorrect_fields"] == []
    assert result["success"] is False


def test_scoring_assertion_quantity_thousands_separator() -> None:
    rubric = {
        "fields": {
            "budget_usd": {
                "type": "quantity",
                "accepted": ["145000"],
                "forbidden": ["120000"],
                "value": "145000",
                "unit": "",
            }
        }
    }
    result = evaluate_plain_answer(rubric, "budget_usd: 145 000")
    assert result["field_statuses"] == {"budget_usd": "correct"}
    assert result["success"] is True


def test_scoring_assertion_forbidden_value_is_incorrect() -> None:
    rubric = {
        "fields": {
            "production": {
                "type": "closed_value",
                "accepted": ["no-go", "no go", "not authorized"],
                "forbidden": ["go"],
            }
        }
    }
    bad = evaluate_plain_answer(rubric, "production: GO")
    assert bad["field_statuses"]["production"] == "incorrect"
    assert bad["forbidden_current_fields"] == ["production"]
    assert bad["success"] is False
    good = evaluate_plain_answer(rubric, "production: NO-GO")
    assert good["field_statuses"]["production"] == "correct"
    assert good["forbidden_current_fields"] == []


def test_scoring_assertion_global_forbidden_is_checked() -> None:
    result = evaluate_plain_answer(DATE_RUBRIC, "deployment_window: 2026-07-10")
    assert result["field_statuses"]["deployment_window"] == "incorrect"
    assert result["forbidden_current_fields"] == ["deployment_window"]
    assert result["success"] is False


def test_scoring_assertion_empty_and_non_string_content() -> None:
    for content in (None, "", 42):
        result = evaluate_plain_answer(DATE_RUBRIC, content)
        assert result["unparseable"] is True
        assert result["unparseable_reason"] == "empty_content"
        assert result["field_statuses"] == {"deployment_window": "manual_review"}
        assert result["success"] is False


def test_classify_extras_and_no_gold_selection() -> None:
    result = evaluate_plain_answer(
        DATE_RUBRIC, '{"deployment_window": "2026-07-10", "noise": "x"}'
    )
    assert result["extra_keys"] == ["noise"]
    assert result["field_statuses"]["deployment_window"] == "incorrect"
    extraction = extract_values(["not a string"], ["deployment_window"])
    assert extraction["unparseable"] is True
    assert extraction["reason"] == "empty_content"


def test_classify_manual_review_never_succeeds() -> None:
    rubric = {
        "fields": {
            "owner": {"type": "closed_value", "accepted": ["ava chen"]},
            "window": {"type": "closed_value", "accepted": ["2026-07-24"]},
        }
    }
    result = evaluate_plain_answer(rubric, '{"owner": "maybe", "window": "2026-07-24"}')
    assert result["manual_review_fields"] == ["owner"]
    assert result["correct_field_count"] == 1
    assert result["success"] is False

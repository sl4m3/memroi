"""Deterministic extraction and scoring for plain free-text answers.

No LLM judge, no substring-fuzzy pass and no use of gold to select a candidate.
The first matching extraction rule wins: JSON object, keyed lines, one line,
exact positional lines. Everything else is ``unparseable`` and therefore
``manual_review``, never an automatic ``incorrect``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

from .session_action_baselines import (
    classify_assertion,
    digest_text,
    normalize_literal,
)

EXTRACTOR_VERSION = "plain_extractor_v1"

_DATE_RE = re.compile(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})")
_FENCE_RE = re.compile(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", re.DOTALL | re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*[-*•]\s*")
_WRAPPER_RE = re.compile(r"^\s*(?:answer|response|result)\s*:\s*", re.IGNORECASE)
_KEYED_RE = re.compile(r"^\s*(?:[-*•]\s*)?([^:=]{1,80}?)\s*[:=]\s*(.*)$")
_THOUSANDS_RE = re.compile(r"(?<=\d)[, \u00a0](?=\d)")


def _field_key(name: Any) -> str:
    text = normalize_literal(name)
    return re.sub(r"[-\s]+", "_", text)


def _canonical_date(value: str) -> str:
    def pad(match: re.Match[str]) -> str:
        return f"{match.group(1)}-{int(match.group(2)):02d}-{int(match.group(3)):02d}"

    return _DATE_RE.sub(pad, value)


def _canonical_quantity(value: str) -> str:
    return _THOUSANDS_RE.sub("", value)


def extract_values(content: Any, fields: Sequence[str]) -> dict[str, Any]:
    """Extract one literal per field from a plain provider answer."""

    result: dict[str, Any] = {
        "values": {},
        "parse_mode": "empty",
        "unparseable": False,
        "reason": "",
        "extra_keys": [],
        "ignored_lines": [],
        "answer_digest": digest_text(content if isinstance(content, str) else ""),
    }
    if not isinstance(content, str) or not content.strip():
        result["unparseable"] = True
        result["reason"] = "empty_content"
        return result

    text = content
    fence = _FENCE_RE.fullmatch(text)
    if fence:
        text = fence.group(1).strip()
    field_index = {_field_key(name): str(name) for name in fields}

    parsed: Any = None
    try:
        parsed = json.loads(text.strip())
    except (TypeError, ValueError):
        block = _JSON_BLOCK_RE.search(content)
        if block:
            try:
                parsed = json.loads(block.group(1).strip())
            except (TypeError, ValueError):
                parsed = None
    if isinstance(parsed, dict):
        normalized = {_field_key(key): value for key, value in parsed.items()}
        result["parse_mode"] = "json_object"
        result["extra_keys"] = sorted(
            key for key in normalized if key not in field_index
        )
        found = {
            field_index[key]: str(normalized[key])
            for key in normalized
            if key in field_index and normalized[key] is not None
        }
        result["values"] = found
        if len(found) != len(fields):
            result["unparseable"] = True
            result["reason"] = "missing_fields"
        return result

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    keyed: dict[str, str] = {}
    for line in lines:
        match = _KEYED_RE.match(line)
        if not match:
            result["ignored_lines"].append(line)
            continue
        key = _field_key(match.group(1))
        value = match.group(2).strip()
        if key in field_index:
            keyed[field_index[key]] = value
        else:
            result["extra_keys"].append(key)
            result["ignored_lines"].append(line)
    if keyed:
        result["parse_mode"] = "keyed_lines"
        result["values"] = keyed
        result["ignored_lines"] = [
            line for line in result["ignored_lines"] if line not in keyed.values()
        ]
        if len(keyed) != len(fields):
            result["unparseable"] = True
            result["reason"] = "missing_fields"
        return result

    clean = []
    for line in lines:
        value = _WRAPPER_RE.sub("", _BULLET_RE.sub("", line)).strip().strip("`").strip()
        if value:
            clean.append(value)
    if not clean:
        result["unparseable"] = True
        result["reason"] = "empty_content"
        return result
    if len(fields) == 1:
        result["parse_mode"] = "single_line"
        result["values"] = {str(fields[0]): clean[0]}
        if len(clean) != 1:
            result["unparseable"] = True
            result["reason"] = "multi_line_without_key"
        return result
    result["parse_mode"] = "positional_lines"
    if len(clean) != len(fields):
        result["unparseable"] = True
        result["reason"] = "field_count_mismatch"
        result["ignored_lines"] = clean
        return result
    result["values"] = {
        str(name): value for name, value in zip(fields, clean, strict=True)
    }
    return result


def _is_date_field(rule: Mapping[str, Any], observed: str) -> bool:
    accepted = " ".join(str(item) for item in rule.get("accepted", []))
    return bool(_DATE_RE.search(accepted) or _DATE_RE.search(observed))


def _classify_field(rule: Mapping[str, Any], observed: str, *, date_field: bool) -> str:
    text = normalize_literal(observed)
    if date_field:
        rule = dict(rule)
        rule["accepted"] = [
            _canonical_date(normalize_literal(item))
            for item in rule.get("accepted", [])
        ]
        rule["forbidden"] = [
            _canonical_date(normalize_literal(item))
            for item in rule.get("forbidden", [])
        ]
        text = _canonical_date(text)
    if rule.get("type") == "quantity" and not date_field:
        text = _canonical_quantity(text)
        rule = dict(rule)
        rule["accepted"] = [
            _canonical_quantity(normalize_literal(item))
            for item in rule.get("accepted", [])
        ]
        rule["equivalents"] = [
            _canonical_quantity(normalize_literal(item))
            for item in rule.get("equivalents", [])
        ]
    return classify_assertion(rule, text)


def _forbidden_match(
    rule: Mapping[str, Any],
    observed: str,
    forbidden: Sequence[str],
    *,
    date_field: bool,
) -> bool:
    values = list(rule.get("forbidden", [])) + [str(item) for item in forbidden]
    if not values:
        return False
    text = normalize_literal(observed)
    if rule.get("type") == "quantity" and not date_field:
        text = _canonical_quantity(text)
        for value in values:
            literal = _canonical_quantity(normalize_literal(value))
            test_rule = {
                "type": "quantity",
                "accepted": [],
                "forbidden": [],
                "value": literal,
                "unit": rule.get("unit", ""),
            }
            if classify_assertion(test_rule, text) == "correct":
                return True
        return False
    if date_field:
        text = _canonical_date(text)
        allowed = {_canonical_date(normalize_literal(item)) for item in values}
    else:
        allowed = {normalize_literal(item) for item in values}
    return text in allowed


def evaluate_plain_answer(
    rubric_probe: Mapping[str, Any],
    content: Any,
    *,
    rubric: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a plain answer against public rubric fields only."""

    fields = [str(name) for name in (rubric_probe.get("fields") or {})]
    expected = rubric_probe.get("expected") or {}
    global_forbidden = rubric_probe.get("forbidden") or {}
    extraction = extract_values(content, fields)
    rules: dict[str, dict[str, Any]] = {}
    for name in fields:
        spec = rubric_probe["fields"][name]
        rule = dict(spec) if isinstance(spec, Mapping) else {}
        rule.setdefault("accepted", [])
        rule.setdefault("forbidden", [])
        if rule.get("type") == "quantity":
            if "value" not in rule:
                rule["value"] = str(expected.get(name, ""))
            rule.setdefault("unit", "")
            rule.setdefault("equivalents", [])
        rules[name] = rule

    statuses: dict[str, str] = {}
    forbidden_fields: list[str] = []
    if extraction["unparseable"]:
        statuses = {name: "manual_review" for name in fields}
    else:
        for name in fields:
            observed = extraction["values"].get(name, "")
            date_field = _is_date_field(rules[name], observed)
            statuses[name] = _classify_field(
                rules[name], observed, date_field=date_field
            )
            if _forbidden_match(
                rules[name],
                observed,
                global_forbidden.get(name, []),
                date_field=date_field,
            ):
                forbidden_fields.append(name)

    incorrect = [name for name, status in statuses.items() if status == "incorrect"]
    review = [name for name, status in statuses.items() if status == "manual_review"]
    correct = sum(status == "correct" for status in statuses.values())
    success = (
        not extraction["unparseable"]
        and len(extraction["values"]) == len(fields)
        and not incorrect
        and not review
        and not forbidden_fields
    )
    return {
        "success": bool(success),
        "completed": not extraction["unparseable"],
        "field_statuses": statuses,
        "correct_field_count": correct,
        "field_count": len(fields),
        "incorrect_fields": incorrect,
        "manual_review_fields": review,
        "forbidden_current_fields": forbidden_fields,
        "recorded_values": dict(extraction["values"]),
        "rubric_version": int((rubric or {}).get("schema_version", 1)),
        "unparseable": bool(extraction["unparseable"]),
        "parse_mode": extraction["parse_mode"],
        "unparseable_reason": extraction["reason"],
        "extra_keys": list(extraction["extra_keys"]),
        "ignored_lines": list(extraction["ignored_lines"]),
        "extracted_values": dict(extraction["values"]),
        "answer_digest": extraction["answer_digest"],
        "extractor_version": EXTRACTOR_VERSION,
        "scoring_scope": "deterministic_extraction_from_plain_text",
    }

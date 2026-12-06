"""Exact, deterministic scoring for closed probe fields.

No LLM judge, no feedback to the agent, no repair call. Equivalents are
declared in the public rubric; historical values remain in storage but are
wrong when returned as the current applicable value.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

_SEPARATORS = re.compile(r"[\s\-_/\\,;]+")
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")
# A comma or space used as a thousands separator (exactly three digits follow
# and the next character is not a digit). Applied repeatedly so that
# "1,000,000" becomes "1000000" without touching decimal fractions.
_THOUSANDS = re.compile(r"(?<=\d)[, ](?=\d{3}(?:\D|$))")


def _strip_thousands(value: object) -> str:
    return _THOUSANDS.sub("", str(value))


def normalize(value: object) -> str:
    """Case-fold, collapse whitespace and fold separator punctuation."""
    if not isinstance(value, str):
        value = str(value)
    return _SEPARATORS.sub(" ", value.casefold()).strip()


def equivalents(field: dict[str, Any]) -> set[str]:
    """All normalised accepted values declared by a rubric field entry.

    ``accepted``, ``equivalents``, ``value`` and ``expected`` all declare
    values the current answer may take. They are merged and normalised so a
    declared synonym (for example ``immediate`` for a zero delay) scores as
    correct.
    """
    values: list[Any] = []
    for key in ("accepted", "equivalents", "value", "expected"):
        declared = field.get(key)
        if isinstance(declared, (list, tuple, set)):
            values.extend(declared)
        elif declared is not None:
            values.append(declared)
    return {normalize(value) for value in values}


def closed_value(value: object, accepted: set[str]) -> bool:
    return normalize(value) in accepted


def quantity(value: object, target: object, tolerance: float = 0.01) -> bool:
    """True when any number in ``value`` matches ``target`` within tolerance.

    All numbers are extracted from the answer, not just the first one. This
    lets a target such as ``1000`` match ``"1000 (was 900)"`` while the same
    scan still detects the forbidden ``900`` in that answer. Thousands
    separators are removed first, so ``"1,000"`` and ``"1 000"`` match
    ``1000``. When either side has no number, fall back to exact normalised
    comparison.
    """
    value_text = _strip_thousands(value)
    target_text = _strip_thousands(target)
    left = [Decimal(item) for item in _NUMBER.findall(value_text)]
    right = [Decimal(item) for item in _NUMBER.findall(target_text)]
    if not left or not right:
        return normalize(value_text) == normalize(target_text)
    try:
        return any(
            abs(item - other) <= Decimal(str(tolerance))
            for item in left
            for other in right
        )
    except InvalidOperation:
        return normalize(value_text) == normalize(target_text)


def evaluate_answer(
    probe: dict[str, Any],
    answer: object,
    *,
    rubric_probe: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one answer against one probe.

    ``probe`` supplies ``expected`` / ``forbidden``. The optional
    ``rubric_probe`` supplies declared ``fields`` (types and accepted
    equivalents) from the published rubric.
    """
    expected = probe.get("expected") or {}
    forbidden = probe.get("forbidden") or {}
    if not isinstance(answer, dict) or set(answer) != set(expected):
        return {"status": "invalid_answer", "success": False}
    if any(
        not isinstance(value, (str, int, float, Decimal)) for value in answer.values()
    ):
        return {"status": "invalid_answer", "success": False}

    fields = (rubric_probe or {}).get("fields", {}) or {}
    incorrect: list[str] = []
    blocked: list[str] = []

    for field, target in expected.items():
        given = answer[field]
        declared = fields.get(field, {}) or {}
        accepted = equivalents(declared) | {normalize(target)}
        if declared.get("type") == "quantity":
            # An exact accepted literal (including declared equivalents such
            # as "immediate") or a numeric match within tolerance is correct.
            correct = closed_value(given, accepted) or quantity(given, target)
        else:
            correct = closed_value(given, accepted)
        if not correct:
            incorrect.append(field)

        bad = list(forbidden.get(field, []))
        bad += list(declared.get("forbidden", []))
        if any(
            (
                quantity(given, candidate)
                if declared.get("type") == "quantity"
                else normalize(given) == normalize(candidate)
            )
            for candidate in bad
        ):
            blocked.append(field)

    return {
        "status": "completed",
        "success": not incorrect and not blocked,
        "incorrect_fields": sorted(set(incorrect)),
        "forbidden_current_fields": sorted(set(blocked)),
    }

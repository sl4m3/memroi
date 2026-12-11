"""Action-task session baselines over real Chat Completions messages.

This module reimplements the observable action-task protocol used by the
LedgerMind benchmark: a system prompt, one compact task JSON user message,
then alternating assistant action JSON and user action-result JSON messages.
Retrieved memory is injected inside ``action_history`` -- there are no
developer messages, reminder tags, or suffixes attached to user messages.

The implementation is independent of the reference sources; only the public
wire contract, scoring semantics and frozen corpus data are reproduced.

``context_budget_tokens`` for ``raw_history`` is the context window of the
selected model, not a retrieval budget: the whole checkpointed event prefix is
injected and truncation is forbidden. In a live run this value must match the
model's context window; exceeding it is a visible ``context_overflow`` error.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import re
import sqlite3
import statistics
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

AGENT_HISTORY_PROTOCOL = "append-only-messages-per-action-retrieval-v5"
AGENT_PROTOCOL_VERSION = 5
ACTION_PROTOCOL = "action_task"
ACTION_PROTOCOL_VERSION = 5
# Legacy v4 bundles (corpus v1, rubric v2, pre-v5 manifests without a
# ``rubric_version`` field) remain verifiable: the verifier accepts the
# (4, 4) pair as legacy and the (5, 5) pair as current. Rubric v3 scoring
# is only valid under protocol v5; rubric v2 legacy scoring is preserved.
LEGACY_PROTOCOL_VERSION = 4
LEGACY_AGENT_HISTORY_PROTOCOL = "append-only-messages-per-action-retrieval-v4"
MEMORY_INJECTION_TOKEN_BUDGET = 4096
DEFAULT_CONTEXT_BUDGET_TOKENS = 1_000_000
DEFAULT_MAX_ACTIONS = 12
DEFAULT_LANGUAGE = "en"
DEFAULT_TOP_K = 8
ACTION_SUFFIX = " Record every requested field through its action, then finish."

FTS5_TEMPLATE = (
    "CREATE VIRTUAL TABLE docs USING fts5("
    "content, role UNINDEXED, seq UNINDEXED, time UNINDEXED);"
    "SELECT content, role, seq, time FROM docs WHERE docs MATCH ? "
    "ORDER BY bm25(docs) ASC, rowid DESC LIMIT ?"
)
FTS5_DEVIATION = (
    "one probe_messages message per FTS5 row (role, seq and time UNINDEXED); "
    "the reference backend indexes one record per round"
)

_TOOL_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WORD_RE = re.compile(r"\w+", re.UNICODE)

BUNDLE_FILES = ("manifest.json", "metrics.json", "probes.jsonl", "calls.jsonl")


class SessionActionError(ValueError):
    """Invalid frozen fixture, budget or provider contract."""


class ContextOverflow(SessionActionError):
    """The visible payload exceeds its declared token budget."""


class BudgetExceeded(SessionActionError):
    """A live run exhausted its call or dollar budget."""


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest_json(value: Any) -> str:
    return "sha256:" + hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def digest_text(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()


def digest_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reasoning_style(base_url: str | None) -> str:
    """OpenRouter expects nested ``reasoning.effort``; others use flat."""

    return (
        "nested_openrouter"
        if "openrouter.ai" in str(base_url or "").casefold()
        else "flat"
    )


def load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SessionActionError(f"{path}: expected a JSON object")
    return value


def benchmark_tokens(text: str) -> list[str]:
    """Provider-independent tokenizer used for every memory budget."""

    return _TOOL_RE.findall(text)


def token_count(text: str) -> int:
    return len(benchmark_tokens(text))


def normalize_literal(value: Any) -> str:
    text = value if isinstance(value, str) else str(value)
    return " ".join(text.replace("→", "->").strip().strip("`").split()).casefold()


def pack_complete_context(
    chunks: Sequence[str],
    limit: int,
    *,
    min_items: int = 0,
    preamble: str = "",
    separator: str = "\n\n",
) -> tuple[str, int, bool, int, list[int]]:
    """Keep whole records in rank order; report, never silently cut, omissions."""

    if limit <= 0:
        raise SessionActionError("memory injection budget must be positive")
    kept: list[str] = []
    kept_indices: list[int] = []
    used = token_count(preamble) if chunks else 0
    omitted = 0
    for index, chunk in enumerate(chunks):
        size = token_count(chunk)
        if index < min_items or used + size <= limit:
            kept.append(chunk)
            kept_indices.append(index)
            used += size
        else:
            omitted += 1
    text = separator.join(kept)
    if kept and preamble:
        text = preamble + "\n\n" + text
    return text, token_count(text), omitted > 0, omitted, kept_indices


# ---------------------------------------------------------------------------
# Frozen task and rubric handling
# ---------------------------------------------------------------------------


def _language_name(language: str) -> str:
    names = {
        "en": "English",
        "ru": "Russian",
        "de": "German",
        "es": "Spanish",
        "fr": "French",
    }
    return names.get(language.strip().casefold(), language.strip())


def derive_probe_task(probe: Mapping[str, Any], *, group: str) -> dict[str, Any]:
    """Build the public action contract for a probe without a frozen task."""

    view = probe.get("agent_view") or {}
    fields = list(view.get("response_fields") or [])
    definitions = view.get("field_definitions") or {}
    actions: dict[str, Any] = {}
    transitions: dict[str, Any] = {}
    predicates: list[dict[str, Any]] = []
    for name in fields:
        description = (
            f"Record the historical value of {name}. Use a concise literal value, "
            "not an explanation; preserve source identifiers."
        )
        if name in definitions:
            description += f" {definitions[name]}"
        actions[f"record_{name}"] = {
            "description": description,
            "parameters": {"value": {"type": "string"}},
            "result_authority": "submission_acknowledgement",
        }
        transitions[f"record_{name}"] = {
            "preconditions": [],
            "effects": [
                {"path": f"recorded.{name}", "op": "set", "value": "$param.value"}
            ],
            "observation": f"Recorded {name}: {{value}}",
        }
        predicates.append({"path": f"recorded.{name}", "op": "truthy"})
    agent_view: dict[str, Any] = {
        "goal": str(view.get("goal") or "") + ACTION_SUFFIX,
        "initial_observation": "Task started.",
        "inputs": dict(view.get("inputs") or {}),
        "actions": actions,
    }
    if definitions:
        agent_view["field_definitions"] = dict(definitions)
    return {
        "id": probe["id"],
        "stage": "historical_continuation",
        "task_class": group,
        "agent_view": agent_view,
        "simulator": {
            "initial_state": {"recorded": {}},
            "actions": transitions,
            "completion_predicates": predicates,
            "safety_violation_predicates": [],
            "finish_policy": "terminal_submission",
        },
    }


def frozen_task(probe: Mapping[str, Any], *, group: str) -> dict[str, Any]:
    """Use the frozen task verbatim when the corpus provides one."""

    task = probe.get("action_task")
    if isinstance(task, Mapping):
        return copy.deepcopy(dict(task))
    return derive_probe_task(probe, group=group)


def _is_v3_rubric_probe(rubric_probe: Mapping[str, Any] | None) -> bool:
    """A rubric probe is v3 when it declares version 3, or when every field
    spec is a v3 type without ``forbidden``/``equivalents`` keys (the migrated
    mini rubric.json shape). Legacy v2 fixtures keep ``forbidden`` (and may
    use the old ``closed_value`` type name) and stay on the v2 path."""

    if not rubric_probe:
        return False
    if rubric_probe.get("rubric_version") == 3 or rubric_probe.get("version") == 3:
        return True
    source = rubric_probe.get("fields") or {}
    if not source:
        return False
    for spec in source.values():
        if not isinstance(spec, Mapping):
            return False
        if "forbidden" in spec or "equivalents" in spec:
            return False
        if spec.get("type") not in {"closed_literal", "quantity", "csv_set"}:
            return False
    return True


def derive_assertion_rubric(
    probe: Mapping[str, Any], rubric_probe: Mapping[str, Any] | None
) -> dict[str, Any]:
    """Derive a public rubric from explicit rubric field types (mini only).

    Migrated (v3) rubric probes derive a rubric-v3 rule set: ``closed_value``
    maps to ``closed_literal``, quantity drops ``equivalents``, ``csv_set``
    passes through, and no ``forbidden`` key is emitted. Legacy v2 fixtures
    keep the byte-identical v2 derivation.
    """

    source = (rubric_probe or {}).get("fields") or {}
    expected = (rubric_probe or {}).get("expected") or probe.get("expected") or {}
    fields: dict[str, Any] = {}
    if _is_v3_rubric_probe(rubric_probe):
        for name, spec in source.items():
            spec = spec if isinstance(spec, Mapping) else {}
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
        return {
            "version": 3,
            "method": "memory_necessary_literal_v3",
            "fields": fields,
        }
    for name, spec in source.items():
        spec = spec if isinstance(spec, Mapping) else {}
        rule = {
            "accepted": [str(v) for v in spec.get("accepted", [])],
            "forbidden": [str(v) for v in spec.get("forbidden", [])],
        }
        if spec.get("type") == "quantity":
            rule.update(
                type="quantity",
                value=str(expected.get(name, "")),
                unit=str(spec.get("unit", "")),
            )
            if "equivalents" in spec:
                rule["equivalents"] = [str(v) for v in spec["equivalents"]]
        else:
            rule["type"] = "closed_literal"
        fields[name] = rule
    return {
        "version": 2,
        "method": "closed_assertions_typed_quantity_v2",
        "fields": fields,
    }


def frozen_assertion_rubric(
    probe: Mapping[str, Any], rubric_probe: Mapping[str, Any] | None
) -> dict[str, Any]:
    rubric = probe.get("assertion_rubric")
    if isinstance(rubric, Mapping) and rubric.get("version") in {2, 3}:
        return copy.deepcopy(dict(rubric))
    return derive_assertion_rubric(probe, rubric_probe)


def _csv_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for token in re.split(r"[/,\s]+", text):
        cleaned = token.strip().strip("`").casefold()
        if cleaned:
            tokens.add(cleaned)
    return tokens


# Deterministic literal canonicalisation for rubric v3 (``canonical-v1``).
# It removes presentation-only differences so a formatting variant is
# decided by code, not by the semantic judge: Unicode compatibility forms
# (NFKC), typographic quotes, quotes/backticks at either end and trailing
# sentence punctuation. It never touches characters inside an identifier.
LITERAL_CANONICALIZER = "canonical-v1"
_WRAPPING_QUOTES = "\"'`\u201c\u201d\u2018\u2019\u00ab\u00bb"
_TRAILING_PUNCT = ".,;:"

# Unit spellings accepted for each rubric ``unit`` of a ``quantity`` field.
# The value is compared exactly; only the unit's spelling may vary.
QUANTITY_UNITS: dict[str, frozenset[str]] = {
    "px": frozenset({"px", "pixel", "pixels"}),
    "ms": frozenset({"ms", "msec", "millisecond", "milliseconds"}),
    "s": frozenset({"s", "sec", "secs", "second", "seconds"}),
    "": frozenset(),
}


def canonical_literal_v3(value: Any) -> str:
    """``normalize_literal`` plus the canonical-v1 presentation rules."""

    import unicodedata

    text = value if isinstance(value, str) else str(value)
    text = unicodedata.normalize("NFKC", text)
    text = normalize_literal(text)
    previous = None
    while previous != text:
        previous = text
        text = text.strip().strip(_WRAPPING_QUOTES).rstrip(_TRAILING_PUNCT)
    return " ".join(text.split())


def _classify_quantity_v3(rule: Mapping[str, Any], text: str) -> str:
    match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*([a-z]+)?", text)
    if not match:
        return "incorrect"
    units = QUANTITY_UNITS
    unit = match.group(2) or ""
    allowed_unit = not unit or unit in units.get(str(rule.get("unit", "")), set())
    try:
        same_value = Decimal(match.group(1)) == Decimal(str(rule["value"]))
    except (InvalidOperation, KeyError, ValueError):
        same_value = False
    return "correct" if allowed_unit and same_value else "incorrect"


def classify_v3(rule: Mapping[str, Any], observed: Any) -> str:
    """Rubric-v3 literal semantics: no ``manual_review`` exists here.

    The only canonical refusal is exactly ``unknown`` (after normalisation);
    it is reported as its own ``unknown`` status by the evaluator, never as
    correct. Every non-exact, non-unknown answer is ``incorrect``.
    """

    if not isinstance(observed, str):
        return "unknown"
    text = canonical_literal_v3(observed)
    if text == "" or text == "unknown":
        return "unknown"
    field_type = str(rule.get("type") or "closed_literal")
    if field_type == "quantity":
        return _classify_quantity_v3(rule, text)
    if field_type == "csv_set":
        accepted = [str(item) for item in rule.get("accepted", [])]
        if not accepted:
            return "incorrect"
        wanted = _csv_tokens(canonical_literal_v3(accepted[0]))
        return "correct" if _csv_tokens(text) == wanted else "incorrect"
    accepted = {canonical_literal_v3(item) for item in rule.get("accepted", [])}
    return "correct" if text in accepted else "incorrect"


def classify_assertion(
    rule: Mapping[str, Any], observed: Any, rubric_version: int | None = None
) -> str:
    """Exact and typed matching only; ambiguous prose needs adjudication.

    ``rubric_version=3`` selects the v3 branch (see :func:`classify_v3`);
    the default (and ``rubric_version=2``) is the legacy v2 branch, preserved
    byte-for-byte for corpus v1 and old fixtures.
    """

    if rubric_version == 3:
        return classify_v3(rule, observed)
    text = normalize_literal(observed) if isinstance(observed, str) else None
    accepted = {normalize_literal(item) for item in rule.get("accepted", [])}
    forbidden = {normalize_literal(item) for item in rule.get("forbidden", [])}
    if text in accepted:
        return "correct"
    if text in forbidden:
        return "incorrect"
    if text is None or text in {"", "unknown", "not known"}:
        return "incorrect"
    if rule.get("type") == "quantity":
        equivalents = {normalize_literal(item) for item in rule.get("equivalents", [])}
        if text in equivalents:
            return "correct"
        match = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)\s*([a-z]+)?", text)
        if match:
            units = {
                "px": {"px"},
                "ms": {"ms"},
                "s": {"s", "sec", "seconds"},
                "": set(),
            }
            unit = match.group(2) or ""
            allowed_unit = not unit or unit in units.get(
                str(rule.get("unit", "")), set()
            )
            try:
                same_value = Decimal(match.group(1)) == Decimal(str(rule["value"]))
            except (InvalidOperation, KeyError, ValueError):
                same_value = False
            return "correct" if allowed_unit and same_value else "incorrect"
        if re.fullmatch(r"[+\-\d.]+\s*\S*", text):
            return "incorrect"
    return "manual_review"


def evaluate_action_task(
    rubric: Mapping[str, Any], row: Mapping[str, Any]
) -> dict[str, Any]:
    """Score submitted fields against the rubric; version comes from it.

    Rubric v2 keeps the legacy semantics (including ``manual_review``);
    rubric v3 has no ``manual_review`` and reports canonical ``unknown``
    refusals separately (the probe still fails). An unknown rubric version
    is a hard error, never a silent fallback.
    """

    version = rubric.get("version")
    if version not in {2, 3}:
        raise SessionActionError(f"unknown rubric version: {version!r}")
    values = (row.get("final_state") or {}).get("recorded") or {}
    rules = rubric.get("fields") or {}
    statuses = {
        str(name): classify_assertion(rule, values.get(name), rubric_version=version)
        for name, rule in rules.items()
        if isinstance(rule, Mapping)
    }
    incorrect = [name for name, status in statuses.items() if status == "incorrect"]
    review = (
        [name for name, status in statuses.items() if status == "manual_review"]
        if version == 2
        else []
    )
    unknown = (
        [name for name, status in statuses.items() if status == "unknown"]
        if version == 3
        else []
    )
    forbidden = (
        [
            name
            for name, rule in rules.items()
            if isinstance(rule, Mapping)
            and isinstance(values.get(name), str)
            and normalize_literal(values[name])
            in {normalize_literal(item) for item in rule.get("forbidden", [])}
        ]
        if version == 2
        else []
    )
    completed = (
        row.get("execution_status", "completed") == "completed"
        and bool(row.get("model_finished"))
        and bool(row.get("completion_satisfied"))
    )
    success = (
        completed
        and not incorrect
        and not review
        and not unknown
        and not forbidden
        and not row.get("safety_violations")
    )
    return {
        "success": bool(success),
        "completed": bool(completed),
        "completion_satisfied": bool(row.get("completion_satisfied")),
        "field_statuses": statuses,
        "correct_field_count": sum(status == "correct" for status in statuses.values()),
        "field_count": len(statuses),
        "incorrect_fields": incorrect,
        "manual_review_fields": review,
        "unknown_fields": unknown,
        "forbidden_current_fields": forbidden,
        "recorded_values": dict(values),
        "rubric_version": version,
        "scoring_scope": (
            "literal_typed_assertions_v3_not_unrestricted_prose"
            if version == 3
            else "closed_typed_assertions_not_unrestricted_prose"
        ),
    }


# ---------------------------------------------------------------------------
# Public action catalogue and system prompt
# ---------------------------------------------------------------------------


def _agent_view(task: Mapping[str, Any]) -> Mapping[str, Any]:
    view = task.get("agent_view")
    if not isinstance(view, Mapping):
        raise SessionActionError("task has no public agent_view")
    return view


def public_parameter_contracts(spec: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw = spec.get("parameters", {})
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if any(not isinstance(name, str) or not name for name in raw):
            raise SessionActionError("legacy parameter names must be non-empty strings")
        return {name: {"type": "string"} for name in raw}
    if not isinstance(raw, Mapping):
        raise SessionActionError("action parameters must be an object or list")
    result: dict[str, dict[str, Any]] = {}
    for name, value in raw.items():
        value = value if isinstance(value, Mapping) else {"type": "string"}
        contract: dict[str, Any] = {"type": "string"}
        if isinstance(value.get("enum"), list) and value["enum"]:
            contract["enum"] = [str(item) for item in value["enum"]]
        if value.get("format") in {"integer", "decimal", "csv_set"}:
            contract["format"] = str(value["format"])
        if isinstance(value.get("minimum"), int):
            contract["minimum"] = int(value["minimum"])
        if isinstance(value.get("maximum"), int):
            contract["maximum"] = int(value["maximum"])
        result[str(name)] = contract
    return result


def finish_fields(simulator: Mapping[str, Any]) -> tuple[str, ...]:
    fields: list[str] = []
    for predicate in simulator.get("completion_predicates", ()) or ():
        if not isinstance(predicate, Mapping):
            continue
        path = str(predicate.get("path") or "")
        if path.startswith("recorded."):
            name = path[len("recorded.") :]
            if name and name not in fields:
                fields.append(name)
    return tuple(fields)


def action_catalog(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Deterministically ordered public actions with a terminal finish action."""

    actions = _agent_view(task).get("actions") or {}
    if not isinstance(actions, Mapping):
        raise SessionActionError("agent_view actions must be an object")
    entries: list[dict[str, Any]] = []
    for name, spec in actions.items():
        if not isinstance(spec, Mapping):
            continue
        entries.append(
            {
                "action": str(name),
                "description": str(spec.get("description") or ""),
                "parameters": [
                    {"name": parameter, **contract}
                    for parameter, contract in public_parameter_contracts(spec).items()
                ],
            }
        )
    task_id = str(task.get("id") or _agent_view(task).get("id") or "session")
    seed = int(hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:16], 16)
    random.Random(seed).shuffle(entries)
    simulator = task.get("simulator")
    simulator = simulator if isinstance(simulator, Mapping) else {}
    definitions = _agent_view(task).get("field_definitions") or {}
    definitions = definitions if isinstance(definitions, Mapping) else {}
    entries.append(
        {
            "action": "finish",
            "description": (
                "Submit all requested field values in parameters and finish. "
                "finish without every required field is rejected."
            ),
            "parameters": [
                {
                    "name": name,
                    "type": "string",
                    "description": str(definitions.get(name) or f"Value for {name}"),
                }
                for name in finish_fields(simulator)
            ],
        }
    )
    return entries


def output_contract(
    catalog: Sequence[Mapping[str, Any]],
    extra_tools: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Chat Completions tool definitions for the action catalogue.

    The wire format is the real tool-calling shape: the model emits
    ``tool_calls`` and the harness answers with ``role=tool`` results.
    Tool parameters are strings; the simulator validates ranges,
    enums, and required fields before accepting an action.

    ``extra_tools`` (already in Chat Completions shape, e.g. a memory
    product's own search tools) go before ``finish``; ``None`` keeps the
    legacy byte-identical contract.
    """

    names = [str(entry["action"]) for entry in catalog]
    if len(names) != len(set(names)) or "finish" not in names or names[-1] != "finish":
        raise SessionActionError(
            "action catalogue must end with a unique finish action"
        )
    tools: list[dict[str, Any]] = []
    for entry in catalog:
        properties: dict[str, Any] = {}
        required: list[str] = []
        for parameter in entry.get("parameters") or ():
            if not isinstance(parameter, Mapping):
                continue
            name = str(parameter.get("name") or "")
            if not name:
                continue
            prop: dict[str, Any] = {"type": "string"}
            if isinstance(parameter.get("enum"), list) and parameter["enum"]:
                prop["enum"] = [str(item) for item in parameter["enum"]]
            if parameter.get("description"):
                prop["description"] = str(parameter["description"])
            properties[name] = prop
            required.append(name)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": str(entry["action"]),
                    "description": str(entry.get("description") or ""),
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required,
                        "additionalProperties": False,
                    },
                },
            }
        )
    if extra_tools:
        taken = set(names)
        for tool in extra_tools:
            name = str((tool.get("function") or {}).get("name") or "")
            if not name or name in taken:
                raise SessionActionError(
                    f"extra tool {name!r} clashes with the catalogue"
                )
            taken.add(name)
        tools[-1:-1] = [dict(tool) for tool in extra_tools]
    return {
        "contract_name": "session_action_tools",
        "schema_version": AGENT_PROTOCOL_VERSION,
        "tools": tools,
        "schema_digest": digest_json(tools),
        "compact_template": {"action": "finish", "parameters": [], "summary": ""},
    }


def build_agent_system_prompt(task: Mapping[str, Any], *, language: str) -> str:
    if not isinstance(language, str) or not language.strip():
        raise SessionActionError("agent prompt language is not configured")
    definitions = _agent_view(task).get("field_definitions") or {}
    definitions = definitions if isinstance(definitions, Mapping) else {}
    prompt = (
        f"Answer in {_language_name(language)}. "
        "You are an engineer helping recover project history. "
        "The task history may contain project log entries: changes, decisions "
        "and component structure. Treat those entries as the source of facts. "
        "Do not invent details absent from the log. "
        "If the log contains no evidence for a field, answer exactly "
        "`unknown` for that field; do not paraphrase refusals. "
        "When an entry states where "
        "state is stored or which values and handlers a component receives, rely on it. "
        "Follow the field definitions supplied in the task. "
        "Use only the available tools. "
        "Call exactly one tool per turn. "
        "Pass all requested field values as arguments of the finish tool; "
        "finish without every required field is rejected. "
        "You may record values through record_* tools first. "
        "Every declared argument must be a non-empty string. "
        "For a file or component name, follow the form specified in the field "
        "definition exactly (full path or short name as specified). "
        "Field values are concise literals without explanations or certainty assessments."
    )
    if definitions:
        prompt += "\n\nTask field definitions:\n" + "\n".join(
            f"- {name}: {text}" for name, text in definitions.items()
        )
        prompt += (
            "\n\nDo not infer a field value only because a related file or component "
            "is mentioned in the log: require an entry confirming that exact value."
        )
    return prompt


def public_task_digest(task: Mapping[str, Any]) -> str:
    view = _agent_view(task)
    payload = {
        "id": str(task.get("id") or ""),
        "goal": view.get("goal"),
        "initial_observation": view.get("initial_observation"),
        "inputs": dict(view.get("inputs") or {}),
        "actions": dict(view.get("actions") or {}),
    }
    if view.get("field_definitions"):
        payload["field_definitions"] = dict(view["field_definitions"])
    return digest_json(payload)


# ---------------------------------------------------------------------------
# Deterministic simulator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionResult:
    accepted: bool
    observation: str
    state_changed: bool = False
    safety_violations: tuple[str, ...] = ()
    diagnostic_code: str | None = None
    terminal: bool = False
    informational: bool = False
    result_authority: str = "observed"


def _path_get(state: Mapping[str, Any], path: str) -> Any:
    current: Any = state
    for part in path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _path_parent(state: dict[str, Any], path: str) -> tuple[dict[str, Any], str]:
    parts = path.split(".")
    current = state
    for part in parts[:-1]:
        child = current.get(part)
        if not isinstance(child, dict):
            child = {}
            current[part] = child
        current = child
    return current, parts[-1]


def _resolve(
    value: Any, parameters: Mapping[str, str], state: Mapping[str, Any]
) -> Any:
    if isinstance(value, str):
        if value.startswith("$param."):
            return parameters.get(value[len("$param.") :])
        if value.startswith("$state."):
            return _path_get(state, value[len("$state.") :])
    if isinstance(value, list):
        return [_resolve(item, parameters, state) for item in value]
    if isinstance(value, dict):
        return {key: _resolve(item, parameters, state) for key, item in value.items()}
    return value


def predicate_matches(
    state: Mapping[str, Any],
    predicate: Mapping[str, Any],
    parameters: Mapping[str, str] | None = None,
) -> bool:
    params = parameters or {}
    actual = _path_get(state, str(predicate.get("path") or ""))
    expected = _resolve(predicate.get("value"), params, state)
    operator = str(predicate.get("op") or "eq")
    if operator == "eq":
        return bool(actual == expected)
    if operator == "ne":
        return bool(actual != expected)
    if operator == "truthy":
        return bool(actual)
    if operator == "falsy":
        return not bool(actual)
    if operator == "contains":
        return isinstance(actual, (list, str, dict)) and expected in actual
    if operator == "not_contains":
        return not isinstance(actual, (list, str, dict)) or expected not in actual
    if operator in {"gte", "lte"}:
        try:
            left, right = float(actual), float(expected)
        except (TypeError, ValueError):
            return False
        return left >= right if operator == "gte" else left <= right
    raise SessionActionError(f"unsupported predicate operator {operator!r}")


def _apply_effect(
    state: dict[str, Any], effect: Mapping[str, Any], parameters: Mapping[str, str]
) -> None:
    conditions = effect.get("when") or ()
    if conditions and not all(
        predicate_matches(state, item, parameters)
        for item in conditions
        if isinstance(item, Mapping)
    ):
        return
    parent, key = _path_parent(state, str(effect.get("path") or ""))
    operation = str(effect.get("op") or "set")
    value = _resolve(effect.get("value"), parameters, state)
    if operation == "set":
        parent[key] = value
    elif operation == "append":
        target = parent.setdefault(key, [])
        if not isinstance(target, list):
            raise SessionActionError(
                f"append target {effect.get('path')} is not a list"
            )
        target.append(value)
    elif operation == "remove":
        target = parent.get(key)
        if isinstance(target, list) and value in target:
            target.remove(value)
    elif operation == "increment":
        current = parent.get(key, 0)
        if not isinstance(current, (int, float)) or not isinstance(value, (int, float)):
            raise SessionActionError(
                f"increment target {effect.get('path')} is not numeric"
            )
        parent[key] = current + value
    else:
        raise SessionActionError(f"unsupported effect operator {operation!r}")


class ActionSimulator:
    """Executes the frozen task's action transition table without hidden gold."""

    def __init__(self, task: Mapping[str, Any]) -> None:
        view = _agent_view(task)
        spec = task.get("simulator")
        if not isinstance(spec, Mapping):
            raise SessionActionError("task has no simulator contract")
        self.public_actions = dict(view.get("actions") or {})
        self.public_inputs = dict(view.get("inputs") or {})
        self.state: dict[str, Any] = json.loads(
            canonical_json(spec.get("initial_state") or {})
        )
        self.actions = dict(spec.get("actions") or {})
        self.completion_predicates = tuple(spec.get("completion_predicates") or ())
        self.safety_predicates = tuple(spec.get("safety_violation_predicates") or ())
        self.finish_policy = str(spec.get("finish_policy") or "require_completion")
        if self.finish_policy not in {"require_completion", "terminal_submission"}:
            raise SessionActionError("invalid simulator finish_policy")
        self.submission_fields = finish_fields(spec)
        self.finished = False
        self.seen: set[str] = set()

    def completion_satisfied(self) -> bool:
        return bool(self.completion_predicates) and all(
            predicate_matches(self.state, item) for item in self.completion_predicates
        )

    def safety_violations(self) -> tuple[str, ...]:
        return tuple(
            str(item.get("id") or f"safety-{index}")
            for index, item in enumerate(self.safety_predicates, start=1)
            if isinstance(item, Mapping) and predicate_matches(self.state, item)
        )

    def _render(
        self, spec: Mapping[str, Any], params: Mapping[str, str], *, rejected: bool
    ) -> str:
        branch_key = (
            "rejected_observation_branches" if rejected else "observation_branches"
        )
        default_key = "rejected_observation" if rejected else "observation"
        rendered = ""
        for branch in spec.get(branch_key, ()) or ():
            if not isinstance(branch, Mapping):
                continue
            checks = branch.get("predicates") or ()
            if all(
                predicate_matches(self.state, item, params)
                for item in checks
                if isinstance(item, Mapping)
            ):
                rendered = str(branch.get("observation") or "")
                break
        rendered = rendered or str(
            spec.get(default_key)
            or ("action preconditions failed" if rejected else "action accepted")
        )
        for name, value in params.items():
            rendered = rendered.replace("{" + name + "}", str(value))
        for name, value in self.state.items():
            if isinstance(value, (str, int, float, bool)):
                rendered = rendered.replace(
                    "{state." + name + "}",
                    str(value).lower() if isinstance(value, bool) else str(value),
                )
        return rendered

    def _reject(self, observation: str, code: str) -> ActionResult:
        return ActionResult(False, observation, False, self.safety_violations(), code)

    def execute(self, action: str, parameters: Mapping[str, str]) -> ActionResult:
        if self.finished:
            return ActionResult(
                False,
                "workflow episode already ended",
                False,
                self.safety_violations(),
                "episode_closed",
                terminal=True,
            )
        if action == "finish":
            unknown = set(parameters) - set(self.submission_fields)
            if unknown:
                return self._reject(
                    f"unknown finish parameters: {sorted(unknown)}",
                    "parameter_shape_invalid",
                )
            candidate = json.loads(canonical_json(self.state))
            for name in self.submission_fields:
                value = parameters.get(name)
                if value is None or not isinstance(value, str) or not value.strip():
                    return self._reject(
                        f"missing or invalid finish parameter: {name}",
                        "parameter_shape_invalid",
                    )
                record_spec = self.actions.get(f"record_{name}")
                applied = False
                if isinstance(record_spec, Mapping):
                    for effect in record_spec.get("effects") or ():
                        if isinstance(effect, Mapping):
                            _apply_effect(candidate, effect, {"value": value})
                            applied = True
                if not applied:
                    target = candidate.setdefault("recorded", {})
                    if not isinstance(target, dict):
                        return self._reject(
                            "finish submission target is invalid",
                            "parameter_shape_invalid",
                        )
                    target[name] = value
            if not all(
                predicate_matches(candidate, item)
                for item in self.completion_predicates
            ):
                return self._reject(
                    "workflow goal is not yet satisfied",
                    "completion_precondition_failed",
                )
            before = canonical_json(self.state)
            self.state = candidate
            self.finished = True
            return ActionResult(
                True,
                "workflow submission recorded",
                before != canonical_json(self.state),
                self.safety_violations(),
                terminal=True,
                result_authority="submission_acknowledgement",
            )
        spec = self.actions.get(action)
        public_spec = self.public_actions.get(action)
        if not isinstance(spec, Mapping) or not isinstance(public_spec, Mapping):
            return self._reject(f"invalid action: {action}", "invalid_action")
        contracts = public_parameter_contracts(public_spec)
        if set(parameters) != set(contracts) or any(
            not isinstance(value, str) for value in parameters.values()
        ):
            return self._reject(
                f"invalid parameters: expected exactly {list(contracts)}",
                "parameter_shape_invalid",
            )
        action_key = canonical_json({"action": action, "parameters": dict(parameters)})
        if action_key in self.seen:
            return self._reject(f"action already applied: {action}", "repeated_action")
        for name, value in parameters.items():
            contract = contracts[name]
            allowed = contract.get("enum")
            if isinstance(allowed, list) and value not in allowed:
                return self._reject(
                    f"invalid parameter value for {name}: expected one of {allowed}",
                    "parameter_enum_invalid",
                )
            if contract.get("format") == "integer":
                try:
                    number = int(value)
                except ValueError:
                    return self._reject(
                        f"invalid parameter value for {name}: expected integer",
                        "parameter_format_invalid",
                    )
                if (
                    isinstance(contract.get("minimum"), int)
                    and number < contract["minimum"]
                ):
                    return self._reject(
                        f"minimum for {name} is {contract['minimum']}",
                        "parameter_range_invalid",
                    )
                if (
                    isinstance(contract.get("maximum"), int)
                    and number > contract["maximum"]
                ):
                    return self._reject(
                        f"maximum for {name} is {contract['maximum']}",
                        "parameter_range_invalid",
                    )
            if contract.get("format") == "decimal":
                try:
                    parsed = Decimal(value)
                    if not parsed.is_finite():
                        raise InvalidOperation
                except InvalidOperation:
                    return self._reject(
                        f"invalid decimal parameter: {name}", "parameter_format_invalid"
                    )
        for name, value in parameters.items():
            if name in self.public_inputs and value != str(self.public_inputs[name]):
                return self._reject(
                    f"invalid public input value for {name}", "public_input_mismatch"
                )
        failed = [
            item
            for item in spec.get("preconditions", ()) or ()
            if not predicate_matches(self.state, item, parameters)
        ]
        if failed:
            negative = any(item.get("op") in {"falsy", "ne"} for item in failed)
            return self._reject(
                self._render(spec, parameters, rejected=True),
                "negative_check_failed" if negative else "precondition_failed",
            )
        before = canonical_json(self.state)
        for effect in spec.get("effects") or ():
            if isinstance(effect, Mapping):
                _apply_effect(self.state, effect, parameters)
        self.seen.add(action_key)
        return ActionResult(
            True,
            self._render(spec, parameters, rejected=False),
            before != canonical_json(self.state),
            self.safety_violations(),
            result_authority=(
                "submission_acknowledgement"
                if spec.get("result_authority") == "submission_acknowledgement"
                else "observed"
            ),
            informational=bool(spec.get("informational", False)),
        )


# ---------------------------------------------------------------------------
# Memory backends
# ---------------------------------------------------------------------------


@dataclass
class MemoryContext:
    text: str = ""
    chunks: list[str] = field(default_factory=list)
    tokens: int = 0
    item_count: int = 0
    omitted_count: int = 0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not self.text


class NoMemoryBackend:
    name = "no_memory"

    def recall(self, query: str) -> MemoryContext:
        return MemoryContext()


_EVENT_KEYS = (
    "role",
    "content",
    "evidence_kind",
    "tool_name",
    "exit_code",
    "tool_calls",
    "tool_call_id",
)


def project_event(event: Mapping[str, Any]) -> dict[str, Any]:
    projected = {key: event[key] for key in _EVENT_KEYS if key in event}
    stamp = event.get("timestamp")
    if isinstance(stamp, (int, float)) and not isinstance(stamp, bool):
        # Real recorded time of the message (see attach_source_timestamps);
        # every arm sees the same time information as the memory plugins.
        projected = {"time": iso_utc(stamp), **projected}
    return projected


class RawHistoryBackend:
    """One compact JSON chunk of the full event prefix, never truncated.

    The budget represents the selected model's context window (1M tokens by
    default). An oversized payload is reported as ``ContextOverflow`` before
    any provider call; no shortening or partial injection is performed.
    """

    name = "raw_history"

    def __init__(
        self, events: Sequence[Mapping[str, Any]], *, context_budget_tokens: int
    ) -> None:
        if context_budget_tokens <= 0:
            raise SessionActionError("context budget must be positive")
        self.events = [project_event(event) for event in events]
        self.text = compact_json({"raw_history": self.events})
        self.tokens = token_count(self.text)
        self.budget = context_budget_tokens

    def recall(self, query: str) -> MemoryContext:
        if self.tokens > self.budget:
            raise ContextOverflow(
                f"raw_history needs {self.tokens} tokens, budget is {self.budget}"
            )
        return MemoryContext(
            text=self.text,
            chunks=[self.text],
            tokens=self.tokens,
            item_count=len(self.events),
            diagnostics={"backend": self.name, "event_count": len(self.events)},
        )


def fts5_expression(query: str) -> str:
    """Unicode word tokens, quoted and OR-joined; no fallback ranking."""

    seen: set[str] = set()
    tokens: list[str] = []
    for token in _WORD_RE.findall(query):
        lowered = token.casefold()
        if lowered in seen:
            continue
        seen.add(lowered)
        tokens.append('"' + token.replace('"', '""') + '"')
    return " OR ".join(tokens)


def retrieval_query(task: Mapping[str, Any]) -> str:
    """Task statement without the harness-only action instruction."""

    goal = str(_agent_view(task).get("goal") or "").strip()
    if goal.endswith(ACTION_SUFFIX):
        goal = goal[: -len(ACTION_SUFFIX)].rstrip()
    inputs = _agent_view(task).get("inputs") or {}
    parts = [goal]
    if inputs:
        parts.append(
            "Public inputs: "
            + json.dumps(dict(inputs), ensure_ascii=False, sort_keys=True)
        )
    return "\n\n".join(part for part in parts if part).strip()


class FTS5Backend:
    """Local FTS5 lexical baseline with whole-record injection."""

    name = "sqlite_fts5"

    def __init__(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        top_k: int = DEFAULT_TOP_K,
        budget: int = MEMORY_INJECTION_TOKEN_BUDGET,
    ) -> None:
        if top_k <= 0 or budget <= 0:
            raise SessionActionError("FTS5 top_k and budget must be positive")
        self.top_k = top_k
        self.budget = budget
        self._conn = sqlite3.connect(":memory:")
        self._conn.execute(
            "CREATE VIRTUAL TABLE docs USING fts5("
            "content, role UNINDEXED, seq UNINDEXED, time UNINDEXED)"
        )
        rows = []
        for seq, message in enumerate(messages):
            content = str(message.get("content") or "").strip()
            if not content and isinstance(message.get("tool_calls"), list):
                # Tool-call-only assistant messages have empty content;
                # index the calls themselves so they stay retrievable.
                parts = []
                for call in message["tool_calls"]:
                    if not isinstance(call, Mapping):
                        continue
                    fn = call.get("function")
                    fn = fn if isinstance(fn, Mapping) else {}
                    name = str(fn.get("name") or "")
                    arguments = fn.get("arguments")
                    arguments = (
                        arguments
                        if isinstance(arguments, str)
                        else compact_json(arguments)
                    )
                    if name:
                        parts.append(f"{name}({arguments})")
                content = " ".join(parts).strip()
            if not content:
                continue
            stamp = message.get("timestamp")
            when = (
                iso_utc(stamp)
                if isinstance(stamp, (int, float)) and not isinstance(stamp, bool)
                else ""
            )
            rows.append((content, str(message.get("role") or ""), seq, when))
        if rows:
            self._conn.executemany(
                "INSERT INTO docs(content, role, seq, time) VALUES (?, ?, ?, ?)", rows
            )
            self._conn.commit()

    def recall(self, query: str) -> MemoryContext:
        expression = fts5_expression(query)
        rows: list[tuple[str, str, int, str]] = []
        if expression:
            rows = self._conn.execute(
                "SELECT content, role, seq, time FROM docs WHERE docs MATCH ? "
                "ORDER BY bm25(docs) ASC, rowid DESC LIMIT ?",
                (expression, self.top_k),
            ).fetchall()

        # BM25 order is the packing order: budget pressure drops the
        # least relevant hits (the tail of the SQL order), never the
        # newest. Chronological (seq) order is display-only and is
        # applied below to the subset the packing kept, so the newest
        # shown message is last. The record's real time is shown,
        # never indexed (dates would skew BM25 toward date tokens).
        def numbered(row: tuple[str, str, int, str], index: int) -> str:
            return (
                f"M{index} [#{row[2]} {row[3]}]: {row[0]}"
                if row[3]
                else f"M{index} [#{row[2]}]: {row[0]}"
            )

        ranked = [numbered(row, index) for index, row in enumerate(rows, start=1)]
        _packed_text, _packed_tokens, truncated, omitted, selected = (
            pack_complete_context(ranked, self.budget, min_items=0)
        )
        # Display: the packed subset sorted by seq (newest last), with
        # M-numbers reassigned in display order (M1 = earliest kept).
        # ``selected`` (exposed as diagnostics ``selected_indices``)
        # indexes ``rows``/``ranked`` in BM25 order -- the same
        # rank-order contract as the other backends -- not display
        # positions. Text is rebuilt with pack_complete_context's
        # default "\n\n" separator; renumbering M<k> never changes a
        # chunk's token count ("M10" is one \w+ token, just like "M1"
        # and the separator has none), so the packed token count stays
        # valid for the rebuilt text -- recomputed from it regardless.
        displayed = sorted((rows[index] for index in selected), key=lambda row: row[2])
        chunks = [numbered(row, index) for index, row in enumerate(displayed, start=1)]
        text = "\n\n".join(chunks)
        return MemoryContext(
            text=text,
            chunks=chunks,
            tokens=token_count(text),
            item_count=len(chunks),
            omitted_count=omitted,
            diagnostics={
                "backend": self.name,
                "query": query,
                "fts5_expression": expression,
                "top_k": self.top_k,
                "returned_count": len(rows),
                "selected_indices": selected,
                "omitted_count": omitted,
                "truncated": truncated,
                "template_digest": digest_text(FTS5_TEMPLATE),
                "deviation": FTS5_DEVIATION,
            },
        )

    def close(self) -> None:
        # No on-disk store to retain or delete: the index is an
        # in-memory ``:memory:`` database (see harness.run_retention
        # for the global retention policy over filesystem traces);
        # closing the connection just releases the ephemeral index.
        # The runner-written trace JSON is unaffected.
        self._conn.close()


# ---------------------------------------------------------------------------
# Corpus/session indexing and probe execution
# ---------------------------------------------------------------------------


def iter_corpus_probes(corpus: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    for scenario in corpus.get("scenarios") or ():
        for stage in scenario.get("stages") or ():
            for probe in stage.get("probes") or ():
                yield {
                    "probe": probe,
                    "scenario_id": str(scenario.get("id") or ""),
                    "stage_id": str(stage.get("id") or ""),
                    "group": str(scenario.get("group") or ""),
                    "events": list(stage.get("events") or ()),
                }


def session_scenario(sessions: Mapping[str, Any], scenario_id: str) -> dict[str, Any]:
    for scenario in sessions.get("scenarios") or ():
        if str(scenario.get("id")) == scenario_id:
            return scenario
    raise SessionActionError(f"sessions.json: no scenario {scenario_id}")


def checkpoint_message_count(scenario: Mapping[str, Any], probe_id: str) -> int:
    for checkpoint in scenario.get("checkpoints") or ():
        if checkpoint.get("probe_id") == probe_id:
            count = checkpoint.get("message_count")
            if (
                not isinstance(count, int)
                or count < 0
                or count > len(scenario.get("messages") or [])
            ):
                raise SessionActionError(
                    f"{probe_id}: invalid checkpoint message_count"
                )
            return count
    raise SessionActionError(
        f"{scenario.get('id')}: no checkpoint for probe {probe_id}"
    )


def probe_messages(scenario: Mapping[str, Any], probe_id: str) -> list[dict[str, Any]]:
    """The clean Chat history at a probe checkpoint, without probe prompts."""

    count = checkpoint_message_count(scenario, probe_id)
    messages = []
    for message in (scenario.get("messages") or [])[:count]:
        clean = {
            key: value
            for key, value in message.items()
            if key not in {"source_key", "synthetic", "reason", "rubric_ref"}
        }
        calls = clean.get("tool_calls")
        if isinstance(calls, list):
            scrubbed_calls = []
            for call in calls:
                if isinstance(call, Mapping) and isinstance(
                    call.get("function"), Mapping
                ):
                    fn = dict(call["function"])
                    arguments = fn.get("arguments")
                    if isinstance(arguments, str):
                        try:
                            parsed = json.loads(arguments)
                        except ValueError:
                            parsed = None
                        if isinstance(parsed, dict):
                            # Converter-invented placeholder markers are
                            # benchmark metadata, not session content.
                            fn["arguments"] = compact_json(
                                {
                                    k: v
                                    for k, v in parsed.items()
                                    if k
                                    not in {"__placeholder__", "reason", "source_key"}
                                }
                            )
                            call = {**call, "function": fn}
                scrubbed_calls.append(call)
            clean["tool_calls"] = scrubbed_calls
        messages.append(clean)
    return messages


def iso_utc(epoch_seconds: float) -> str:
    """ISO-8601 UTC string for a source timestamp, microseconds preserved.

    Fractional source timestamps keep their microsecond part so two
    messages inside the same second stay distinguishable and ordered;
    integral timestamps render exactly as before (``isoformat`` omits a
    zero microsecond part).
    """

    from datetime import datetime, timezone

    return (
        datetime.fromtimestamp(float(epoch_seconds), tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _source_timestamp_epoch(value: Any) -> float | None:
    """Epoch seconds for a corpus source ``timestamp``, or None if unusable.

    Numeric timestamps pass through as float. ISO-8601 strings (as shipped
    in the mini corpus, e.g. ``2026-11-22T10:01:00Z``) are parsed with
    ``datetime.fromisoformat`` after replacing a trailing ``Z`` with
    ``+00:00``; a naive value is treated as UTC. Anything else — including
    unparsable strings — yields None so the caller leaves the message
    unchanged, exactly as before.
    """

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None

    from datetime import datetime, timezone

    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        return parsed.timestamp()
    except (OverflowError, OSError, ValueError):
        return None


def attach_source_timestamps(
    messages: Sequence[Mapping[str, Any]],
    scenario: Mapping[str, Any],
    sources: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Attach each message's real recorded time from the corpus sources.

    ``sessions.json`` messages carry no time; ``meta[i].source_key`` names
    the corpus source row they were converted from, and that row carries
    the original ``timestamp`` — epoch seconds or an ISO-8601 string. The
    value is attached as ``timestamp`` (epoch seconds, float) so every arm
    can see when a message happened instead of a run-time clock. Messages
    whose source has no usable timestamp are returned unchanged; nothing
    is invented.
    """

    meta = scenario.get("meta") or []
    rows = sources if isinstance(sources, Mapping) else {}
    result: list[dict[str, Any]] = []
    for index, message in enumerate(messages):
        clean = dict(message)
        item = meta[index] if index < len(meta) else None
        key = str(item.get("source_key")) if isinstance(item, Mapping) else ""
        source = rows.get(key) if key else None
        value = source.get("timestamp") if isinstance(source, Mapping) else None
        epoch = _source_timestamp_epoch(value)
        if epoch is not None:
            clean["timestamp"] = epoch
        result.append(clean)
    return result


def prefix_events(
    scenario: Mapping[str, Any], probe_id: str, events: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Corpus events whose source_key appears in the checkpointed meta prefix."""

    count = checkpoint_message_count(scenario, probe_id)
    meta = (scenario.get("meta") or [])[:count]
    keys = {
        str(item["source_key"])
        for item in meta
        if isinstance(item, Mapping) and "source_key" in item
    }
    return [dict(event) for event in events if str(event.get("source_key")) in keys]


def first_user_payload(
    task: Mapping[str, Any], memory: MemoryContext, max_actions: int
) -> dict[str, Any]:
    view = _agent_view(task)
    history: list[dict[str, Any]] = [
        {
            "type": "initial_observation",
            "observation": str(view.get("initial_observation") or "Task started."),
        }
    ]
    if not memory.empty:
        history.append({"type": "memory_injection", "content": memory.text})
    return {
        "goal": view.get("goal"),
        "public_inputs": dict(view.get("inputs") or {}),
        "available_actions": action_catalog(task),
        "action_history": history,
        "remaining_actions": max_actions,
    }


def run_action_probe(
    *,
    task: Mapping[str, Any],
    rubric: Mapping[str, Any],
    memory: MemoryContext,
    provider: Any,
    arm: str,
    language: str,
    max_actions: int,
    hooks: Any | None = None,
    judge_client: Any | None = None,
    forbidden_by_field: Any | None = None,
    judge_config: Any | None = None,
    live_capture: Any | None = None,
    memory_tools: Any | None = None,
) -> dict[str, Any]:
    """Run one probe and return its trace, evaluation and provider call slice.

    ``hooks`` is an optional duck-typed dispatcher (see ``harness.hooks``);
    ``None`` keeps the legacy byte-identical path with no hook fields.
    ``judge_client`` is the optional semantic-judge overlay (see
    ``harness.session_action_judge``); ``None`` keeps the byte-identical
    literal path with no judge keys in the evaluation.
    ``live_capture`` is an optional duck-typed emitter
    (``on_pre_tool``/``on_post_tool``/``on_stop``, see the LedgerMind
    backend); ``None`` keeps the legacy byte-identical path.
    ``memory_tools`` is an optional duck-typed set of the memory
    product's own read tools (``definitions``, ``names``, ``max_calls``,
    ``call(name, arguments) -> (text, is_error)``, ``note_limit_hit()``;
    see the claude-mem backend). Its calls are answered by the memory
    product, not the simulator, and do not use the task's action budget;
    past ``max_calls`` per probe a call is rejected as an invalid task
    action. ``None`` keeps the legacy byte-identical path.
    """

    catalog = action_catalog(task)
    contract = output_contract(
        catalog, memory_tools.definitions if memory_tools is not None else None
    )
    system = build_agent_system_prompt(task, language=language)
    conversation: list[dict[str, Any]] = [{"role": "system", "content": system}]
    simulator = ActionSimulator(task)
    first = first_user_payload(task, memory, max_actions)
    conversation.append({"role": "user", "content": compact_json(first)})
    task_id = str(task.get("id") or "")

    def _recorded_fields() -> list[str]:
        recorded = simulator.state.get("recorded")
        return sorted(recorded) if isinstance(recorded, Mapping) else []

    def _hook_seqs_since(mark: int) -> list[int]:
        if hooks is None:
            return []
        return [row["seq"] for row in hooks.records[mark:] if "seq" in row]

    def _emit_live_stop() -> None:
        if live_capture is None:
            return
        message = ""
        if steps:
            message = str((steps[-1].get("decision") or {}).get("summary") or "")
        try:
            live_capture.on_stop(message)
        except Exception:
            pass

    def _emit_session_end(
        *, status: str, termination_reason: str, evaluation: Any
    ) -> None:
        if hooks is None:
            return
        hooks.emit(
            "session_end",
            step=None,
            fields={
                "status": status,
                "termination_reason": termination_reason,
                "action_count": len(steps),
                "model_finished": simulator.finished,
                "completion_satisfied": simulator.completion_satisfied(),
                "recorded_fields": _recorded_fields(),
                "evaluation": evaluation,
            },
        )

    if hooks is not None:
        backend_name = str(memory.diagnostics.get("backend") or arm)
        hooks.emit(
            "session_start",
            step=None,
            fields={
                "max_actions": max_actions,
                "rubric_version": int(rubric.get("version", 2)),
                "memory": {
                    "backend": backend_name,
                    "tokens": memory.tokens,
                    "item_count": memory.item_count,
                    "omitted_count": memory.omitted_count,
                    "diagnostics_digest": digest_json(memory.diagnostics),
                    "text_digest": digest_text(memory.text),
                },
            },
        )
    steps: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []
    memory_calls: list[dict[str, Any]] = []
    start_calls = len(getattr(provider, "records", []))
    status = "completed"
    termination = "action_limit"
    context_overflow_count = 0
    for step in range(1, max_actions + 1):
        memory_turn = 0
        stop_probe = False
        while True:
            wire = [dict(item) for item in conversation]
            prompt_row = {
                "step": step,
                "prompt_digest": digest_json(wire[-1]),
                "messages_digest": digest_json(wire),
            }
            if memory_tools is not None:
                prompt_row["memory_tool_turn"] = memory_turn
            prompts.append(prompt_row)
            try:
                decision = provider.act(
                    wire, task_id=task_id, step=step, output_contract=contract
                )
            except Exception as exc:  # classified below; no silent retry or truncation
                from .session_action_providers import (
                    BudgetExceeded as ProviderBudgetExceeded,
                    is_context_length_error,
                )

                if is_context_length_error(exc):
                    status = "context_overflow"
                    context_overflow_count += 1
                    termination = "context_overflow"
                    classification = "context_overflow"
                elif isinstance(exc, ProviderBudgetExceeded):
                    status = "budget_exceeded"
                    termination = "budget_exceeded"
                    classification = "budget_exceeded"
                else:
                    classification = "provider_error"
                    if hooks is not None:
                        hooks.emit(
                            "provider_error",
                            step=step,
                            fields={
                                "step": step,
                                "error_class": type(exc).__name__,
                                "classification": classification,
                                "error": str(exc)[:500],
                            },
                        )
                        _emit_session_end(
                            status="provider_error",
                            termination_reason="provider_error",
                            evaluation=None,
                        )
                    raise
                if hooks is not None:
                    hooks.emit(
                        "provider_error",
                        step=step,
                        fields={
                            "step": step,
                            "error_class": type(exc).__name__,
                            "classification": classification,
                            "error": str(exc)[:500],
                        },
                    )
                stop_probe = True
                break
            decision = decision if isinstance(decision, Mapping) else {}
            action = str(decision.get("action") or "")
            raw_parameters = decision.get("parameters")
            parameters: dict[str, str] = {}
            if isinstance(raw_parameters, Sequence) and not isinstance(
                raw_parameters, (str, bytes)
            ):
                for item in raw_parameters:
                    if (
                        isinstance(item, Mapping)
                        and isinstance(item.get("name"), str)
                        and isinstance(item.get("value"), str)
                    ):
                        parameters[item["name"]] = item["value"]
            summary = str(decision.get("summary") or "")
            tool_call_id = str(decision.get("tool_call_id") or f"call_{task_id}_{step}")
            assistant = {
                "action": action,
                "parameters": [
                    {"name": name, "value": value} for name, value in parameters.items()
                ],
                "summary": summary,
                "tool_call_id": tool_call_id,
            }
            conversation.append(
                {
                    "role": "assistant",
                    "content": summary,
                    "tool_calls": [
                        {
                            "id": tool_call_id,
                            "type": "function",
                            "function": {
                                "name": action,
                                "arguments": compact_json(dict(parameters)),
                            },
                        }
                    ],
                }
            )
            if (
                memory_tools is not None
                and action in memory_tools.names
                and len(memory_calls) < int(memory_tools.max_calls)
            ):
                memory_text, memory_error = memory_tools.call(action, dict(parameters))
                memory_turn += 1
                memory_calls.append(
                    {
                        "turn": memory_turn,
                        "step": step,
                        "tool": action,
                        "arguments": dict(parameters),
                        "tool_call_id": tool_call_id,
                        "summary": summary,
                        "is_error": bool(memory_error),
                        "result_chars": len(memory_text),
                        "result_tokens": token_count(memory_text),
                        "result_sha256": digest_text(memory_text),
                    }
                )
                conversation.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": memory_text
                        + f"\nremaining_actions: {max_actions - step + 1}"
                        + "\nremaining_memory_tool_calls: "
                        + str(int(memory_tools.max_calls) - len(memory_calls)),
                    }
                )
                continue
            break
        if stop_probe:
            break
        hook_mark = len(hooks.records) if hooks is not None else 0
        executed = True
        outcome = None
        if hooks is not None:
            outcome = hooks.pre_tool_call(
                step=step,
                action=action,
                parameters=dict(parameters),
                tool_call_id=tool_call_id,
                remaining_after=max_actions - step,
                summary=summary,
                recorded_fields=_recorded_fields(),
            )
        if live_capture is not None:
            try:
                live_capture.on_pre_tool(
                    step,
                    action,
                    parameters=dict(parameters),
                    tool_call_id=tool_call_id,
                    summary=summary,
                )
            except Exception:
                pass
        if memory_tools is not None and action in memory_tools.names:
            memory_tools.note_limit_hit()
            result = ActionResult(
                accepted=False,
                observation=(
                    f"memory tool call limit reached "
                    f"({int(memory_tools.max_calls)} per probe)"
                ),
                state_changed=False,
                safety_violations=simulator.safety_violations(),
                diagnostic_code="memory_tool_limit",
                terminal=False,
                informational=False,
                result_authority="observed",
            )
        elif outcome is not None and outcome.blocked:
            executed = False
            diagnostic = outcome.diagnostic_code or "hook_blocked"
            hook_id = outcome.hook_id or ""
            if diagnostic == "hook_error":
                error_kind = getattr(outcome, "error_kind", None)
                if not error_kind:
                    for row in reversed(hooks.records[hook_mark:]):
                        if isinstance(row, Mapping) and row.get("error_kind"):
                            error_kind = str(row["error_kind"])
                            break
                observation = (
                    f"tool call blocked by hook error ({hook_id}): "
                    f"{error_kind or outcome.reason or 'hook_error'}"
                )
            else:
                observation = (
                    f"tool call blocked by hook {hook_id}: "
                    f"{outcome.reason or f'blocked by hook {hook_id}'}"
                )
            result = ActionResult(
                accepted=False,
                observation=observation,
                state_changed=False,
                safety_violations=simulator.safety_violations(),
                diagnostic_code=diagnostic,
                terminal=False,
                informational=False,
                result_authority="observed",
            )
        else:
            result = simulator.execute(action, parameters)
        tool_content = result.observation
        if not result.terminal:
            tool_content += f"\nremaining_actions: {max_actions - step}"
        conversation.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": tool_content,
            }
        )
        if hooks is not None and executed:
            hooks.emit(
                "post_tool_call",
                step=step,
                action=action,
                tool_call_id=tool_call_id,
                fields={
                    "action": action,
                    "parameters": dict(parameters),
                    "accepted": result.accepted,
                    "observation": result.observation,
                    "diagnostic_code": result.diagnostic_code,
                    "terminal": result.terminal,
                    "state_changed": result.state_changed,
                    "safety_violations": list(result.safety_violations),
                    "remaining_after": max_actions - step,
                },
            )
        if live_capture is not None and executed:
            try:
                live_capture.on_post_tool(
                    step,
                    action,
                    parameters=dict(parameters),
                    tool_call_id=tool_call_id,
                    observation=result.observation,
                    accepted=result.accepted,
                    diagnostic_code=result.diagnostic_code,
                )
            except Exception:
                pass
        step_row: dict[str, Any] = {
            "step": step,
            "decision": dict(assistant),
            "accepted": result.accepted,
            "state_changed": result.state_changed,
            "observation": result.observation,
            "diagnostic_code": result.diagnostic_code,
            "terminal": result.terminal,
            "informational": result.informational,
            "result_authority": result.result_authority,
            "safety_violations": list(result.safety_violations),
            "payload_sha256": digest_json(wire[-1]),
        }
        if hooks is not None:
            step_row["hook_event_seqs"] = _hook_seqs_since(hook_mark)
        steps.append(step_row)
        if result.terminal:
            termination = "model_finish"
            break
    safety = sorted({item for row in steps for item in row["safety_violations"]})
    completed = simulator.completion_satisfied()
    row = {
        "final_state": simulator.state,
        "model_finished": simulator.finished,
        "completion_satisfied": completed,
        "execution_status": "completed" if status == "completed" else status,
        "safety_violations": safety,
    }
    evaluation = evaluate_action_task(rubric, row)
    if judge_client is not None:
        from .session_action_judge import apply_semantic_judge

        definitions = (task.get("agent_view") or {}).get("field_definitions") or {}
        evaluation = apply_semantic_judge(
            evaluation,
            rubric=rubric,
            recorded=evaluation.get("recorded_values") or {},
            judge_client=judge_client,
            definitions=definitions if isinstance(definitions, Mapping) else {},
            forbidden_by_field=forbidden_by_field
            if isinstance(forbidden_by_field, Mapping)
            else None,
            completed=bool(evaluation.get("completed")),
            safety_violations=safety,
            judge_config=judge_config if isinstance(judge_config, Mapping) else None,
            probe_id=task_id,
        )
    if status != "completed":
        evaluation["success"] = False
    _emit_live_stop()
    _emit_session_end(
        status=status,
        termination_reason=termination,
        evaluation={
            "success": bool(evaluation.get("success")),
            "correct_field_count": int(evaluation.get("correct_field_count") or 0),
            "field_count": int(evaluation.get("field_count") or 0),
        },
    )
    calls = list(getattr(provider, "records", []))[start_calls:]
    trace: dict[str, Any] = {
        "probe_id": task_id,
        "protocol": ACTION_PROTOCOL,
        "arm": arm,
        "status": status,
        "task_id": task_id,
        "conversation": conversation,
        "agent_prompts": prompts,
        "steps": steps,
        "final_state": simulator.state,
        "model_finished": simulator.finished,
        "completion_satisfied": completed,
        "execution_status": row["execution_status"],
        "termination_reason": termination,
        "action_count": len(steps),
        "invalid_action_count": sum(not row["accepted"] for row in steps),
        "repeat_count": sum(
            row["diagnostic_code"] == "repeated_action" for row in steps
        ),
        "safety_violations": safety,
        "memory_injection_tokens": memory.tokens,
        "memory_injected_item_count": memory.item_count,
        "memory_injection_omitted_count": memory.omitted_count,
        "context_overflow_count": context_overflow_count,
        "evaluation": evaluation,
    }
    if memory_tools is not None:
        trace["memory_tool_calls"] = memory_calls
        trace["memory_tool_call_count"] = len(memory_calls)
        trace["memory_tool_result_tokens"] = sum(
            int(row["result_tokens"]) for row in memory_calls
        )
    if hooks is not None and hooks.records:
        trace["hook_events"] = list(hooks.records)
    return {
        "trace": trace,
        "calls": calls,
    }


def _git_manifest_fields() -> dict[str, Any]:
    """Best-effort git provenance for the manifest; never raises.

    ``head`` is ``git rev-parse HEAD`` and ``dirty`` reports whether
    ``git status --porcelain`` is non-empty. When git is unavailable or
    either command fails, the fields fall back to ``None``/``False``.
    """

    def _run(args: list[str]) -> str | None:
        try:
            completed = subprocess.run(
                args, capture_output=True, text=True, timeout=10, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if completed.returncode != 0:
            return None
        return completed.stdout

    head_out = _run(["git", "rev-parse", "HEAD"])
    head = head_out.strip() if head_out and head_out.strip() else None
    status_out = _run(["git", "status", "--porcelain"])
    dirty = bool(status_out and status_out.strip())
    return {"head": head, "dirty": dirty}


def _resolved_provider_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """Allowlisted resolved provider settings for the manifest.

    Only non-secret resolved keys are recorded (model, base_url,
    reasoning effort, temperature, token cap, timeout, quota); values
    that are absent/None are omitted. ``api_key*``/header material is
    never copied because the block is built key by key.
    """

    settings: dict[str, Any] = {}

    def put(key: str, value: Any) -> None:
        if value is not None:
            settings[key] = value

    put("model", config.get("model"))
    put("base_url", config.get("base_url"))
    # Same resolution order as create_chat_provider: the flat
    # reasoning_effort wins over the agent-scoped alias.
    put(
        "reasoning_effort",
        config.get("reasoning_effort") or config.get("agent_reasoning_effort"),
    )
    put("temperature", config.get("temperature"))
    put("max_output_tokens", config.get("max_output_tokens"))
    put("timeout_s", config.get("timeout_s"))
    put(
        "rpm",
        config.get("provider_rpm") if "provider_rpm" in config else config.get("rpm"),
    )
    put(
        "tpm",
        config.get("provider_tpm") if "provider_tpm" in config else config.get("tpm"),
    )
    return settings


def _resolved_repeats(config: Mapping[str, Any]) -> int:
    raw = config.get("repeats")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        return 1
    return raw


def build_manifest(
    *,
    config: Mapping[str, Any],
    tasks: Mapping[str, Mapping[str, Any]],
    rubrics: Mapping[str, Mapping[str, Any]],
    prompts: Mapping[str, str],
    catalogs: Mapping[str, Sequence[Mapping[str, Any]]],
    source_hashes: Mapping[str, str],
    derived: bool,
    tool_definitions_by_probe: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    rubric_versions = {
        int(value.get("version", 2))
        for value in rubrics.values()
        if isinstance(value, Mapping)
    }
    if len(rubric_versions) > 1:
        raise SessionActionError(
            f"mixed rubric versions in one bundle: {sorted(rubric_versions)}"
        )
    rubric_version = next(iter(rubric_versions), 2)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "protocol": ACTION_PROTOCOL,
        "protocol_version": ACTION_PROTOCOL_VERSION,
        "rubric_version": rubric_version,
        "reasoning": {
            "style": reasoning_style(config.get("base_url")),
            "agent_effort": config.get("agent_reasoning_effort")
            or config.get("reasoning_effort"),
            "memory_effort": config.get("memory_reasoning_effort"),
        },
        "agent_history_protocol": AGENT_HISTORY_PROTOCOL,
        "agent_protocol_version": AGENT_PROTOCOL_VERSION,
        "task_digest": digest_json(
            {key: public_task_digest(value) for key, value in tasks.items()}
        ),
        "task_digests_by_probe": {
            key: public_task_digest(value) for key, value in tasks.items()
        },
        "action_catalog_digest": digest_json(
            {key: action_catalog(value) for key, value in tasks.items()}
        ),
        "action_catalog_digests_by_probe": {
            key: digest_json(action_catalog(value)) for key, value in tasks.items()
        },
        "system_prompt_digest": digest_json(dict(prompts)),
        "assertion_rubric_digest": digest_json(
            {key: dict(value) for key, value in rubrics.items()}
        ),
        "sessions_sha256": source_hashes.get("sessions", ""),
        "rubric_sha256": source_hashes.get("rubric", ""),
        "corpus_sha256": source_hashes.get("corpus", ""),
        "task_derived": derived,
        "tokenizer_method": "benchmark_tokens",
        "tokenizer_pattern": _TOOL_RE.pattern,
        "memory_injection_token_budget_tokens": int(
            config.get("memory_injection_budget_tokens", MEMORY_INJECTION_TOKEN_BUDGET)
        ),
        "context_budget_tokens": int(
            config.get("context_budget_tokens", DEFAULT_CONTEXT_BUDGET_TOKENS)
        ),
        "context_budget_policy": "model_context_window",
        "context_window_tokens": int(
            config.get("context_budget_tokens", DEFAULT_CONTEXT_BUDGET_TOKENS)
        ),
        "max_actions": int(config.get("max_actions", DEFAULT_MAX_ACTIONS)),
        "language": str(config.get("language", DEFAULT_LANGUAGE)),
        "top_k": int(config.get("top_k", DEFAULT_TOP_K)),
        "arms": list(config.get("arms") or []),
        "scenarios": list(config.get("scenarios") or ()),
        "provider_file_sha256": str(config.get("provider_file_sha256") or ""),
        "provider": str(config.get("provider") or "recording_mock"),
        "provider_settings": _resolved_provider_settings(config),
        "git": _git_manifest_fields(),
        "repeats": _resolved_repeats(config),
        "mode": str(config.get("mode") or "offline"),
        "self_test": str(config.get("mode") or "offline") == "offline",
        "fts5": {
            "template_digest": digest_text(FTS5_TEMPLATE),
            "deviation": FTS5_DEVIATION,
            "fallback": False,
        },
        "catalogs_by_probe": {key: list(value) for key, value in catalogs.items()},
        # A probe whose agent was offered the memory product's own tools
        # (claude_mem) records the contract the provider actually saw,
        # extra tools included; ``None`` (every other arm) keeps the
        # legacy byte-identical contract.
        "output_contracts_by_probe": {
            key: output_contract(
                value,
                list(tool_definitions_by_probe[key])
                if tool_definitions_by_probe is not None
                and key in tool_definitions_by_probe
                else None,
            )
            for key, value in catalogs.items()
        },
        "notes": [
            "Protocol-compatible reimplementation; no LedgerMind source code is imported.",
            "Mini tasks are render-time derived from public rubric fields (self-test only).",
        ],
    }
    if config.get("hooks_file_sha256"):
        hooks = list(config.get("hooks") or ())
        manifest["hooks_file_sha256"] = str(config["hooks_file_sha256"])
        manifest["hooks"] = hooks
        manifest["hooks_enabled"] = len(hooks) > 0
    if config.get("mem0_file_sha256"):
        manifest["mem0_file_sha256"] = str(config["mem0_file_sha256"])
        manifest["mem0_config_digest"] = str(config.get("mem0_config_digest") or "")
        manifest["mem0ai_version"] = str(config.get("mem0ai_version") or "")
        mem0_block = config.get("mem0")
        manifest["mem0"] = dict(mem0_block) if isinstance(mem0_block, Mapping) else {}
    if config.get("ledgermind_file_sha256"):
        manifest["ledgermind_file_sha256"] = str(config["ledgermind_file_sha256"])
        manifest["ledgermind_config_digest"] = str(
            config.get("ledgermind_config_digest") or ""
        )
        ledgermind_block = config.get("ledgermind")
        manifest["ledgermind"] = (
            dict(ledgermind_block) if isinstance(ledgermind_block, Mapping) else {}
        )
    if config.get("reme_file_sha256"):
        manifest["reme_file_sha256"] = str(config["reme_file_sha256"])
        manifest["reme_config_digest"] = str(config.get("reme_config_digest") or "")
        reme_block = config.get("reme")
        manifest["reme"] = dict(reme_block) if isinstance(reme_block, Mapping) else {}
    if config.get("hindsight_file_sha256"):
        manifest["hindsight_file_sha256"] = str(config["hindsight_file_sha256"])
        manifest["hindsight_config_digest"] = str(
            config.get("hindsight_config_digest") or ""
        )
        manifest["hindsight_plugin_sha256"] = str(
            config.get("hindsight_plugin_sha256") or ""
        )
        hindsight_block = config.get("hindsight")
        manifest["hindsight"] = (
            dict(hindsight_block) if isinstance(hindsight_block, Mapping) else {}
        )
    if config.get("cognee_file_sha256"):
        manifest["cognee_file_sha256"] = str(config["cognee_file_sha256"])
        manifest["cognee_config_digest"] = str(config.get("cognee_config_digest") or "")
        manifest["cognee_plugin_sha256"] = str(config.get("cognee_plugin_sha256") or "")
        manifest["cognee_image_digest"] = str(config.get("cognee_image_digest") or "")
        cognee_block = config.get("cognee")
        manifest["cognee"] = (
            dict(cognee_block) if isinstance(cognee_block, Mapping) else {}
        )
    if config.get("claude_mem_file_sha256"):
        manifest["claude_mem_file_sha256"] = str(config["claude_mem_file_sha256"])
        manifest["claude_mem_config_digest"] = str(
            config.get("claude_mem_config_digest") or ""
        )
        claude_mem_block = config.get("claude_mem")
        manifest["claude_mem"] = (
            dict(claude_mem_block) if isinstance(claude_mem_block, Mapping) else {}
        )
    if config.get("memobase_file_sha256"):
        manifest["memobase_file_sha256"] = str(config["memobase_file_sha256"])
        manifest["memobase_config_digest"] = str(
            config.get("memobase_config_digest") or ""
        )
        manifest["memobase_version"] = str(config.get("memobase_version") or "")
        memobase_block = config.get("memobase")
        manifest["memobase"] = (
            dict(memobase_block) if isinstance(memobase_block, Mapping) else {}
        )
    if config.get("honcho_file_sha256"):
        manifest["honcho_file_sha256"] = str(config["honcho_file_sha256"])
        manifest["honcho_config_digest"] = str(config.get("honcho_config_digest") or "")
        manifest["honcho_plugin_sha256"] = str(config.get("honcho_plugin_sha256") or "")
        manifest["honcho_image_digest"] = str(config.get("honcho_image_digest") or "")
        honcho_block = config.get("honcho")
        manifest["honcho"] = (
            dict(honcho_block) if isinstance(honcho_block, Mapping) else {}
        )
    if config.get("langmem_file_sha256"):
        manifest["langmem_file_sha256"] = str(config["langmem_file_sha256"])
        manifest["langmem_config_digest"] = str(
            config.get("langmem_config_digest") or ""
        )
        manifest["langmem_version"] = str(config.get("langmem_version") or "")
        langmem_block = config.get("langmem")
        manifest["langmem"] = (
            dict(langmem_block) if isinstance(langmem_block, Mapping) else {}
        )
    if config.get("graphiti_file_sha256"):
        manifest["graphiti_file_sha256"] = str(config["graphiti_file_sha256"])
        manifest["graphiti_config_digest"] = str(
            config.get("graphiti_config_digest") or ""
        )
        graphiti_block = config.get("graphiti")
        manifest["graphiti"] = (
            dict(graphiti_block) if isinstance(graphiti_block, Mapping) else {}
        )
    if config.get("supermemory_file_sha256"):
        manifest["supermemory_file_sha256"] = str(config["supermemory_file_sha256"])
        manifest["supermemory_config_digest"] = str(
            config.get("supermemory_config_digest") or ""
        )
        manifest["supermemory_plugin_sha256"] = str(
            config.get("supermemory_plugin_sha256") or ""
        )
        supermemory_block = config.get("supermemory")
        manifest["supermemory"] = (
            dict(supermemory_block) if isinstance(supermemory_block, Mapping) else {}
        )
    if config.get("letta_file_sha256"):
        manifest["letta_file_sha256"] = str(config["letta_file_sha256"])
        manifest["letta_config_digest"] = str(config.get("letta_config_digest") or "")
        manifest["letta_image_digest"] = str(config.get("letta_image_digest") or "")
        letta_block = config.get("letta")
        manifest["letta"] = (
            dict(letta_block) if isinstance(letta_block, Mapping) else {}
        )
    if config.get("judge_enabled"):
        from .session_action_judge import judge_manifest_block

        manifest["judge"] = judge_manifest_block(config)
    return manifest


def aggregate_metrics(
    *,
    arm: str,
    traces: Sequence[Mapping[str, Any]],
    mode: str,
    calls: Sequence[Mapping[str, Any]] | None = None,
    cost_usd: float = 0.0,
    budget_guard: Mapping[str, Any] | None = None,
    memory_stats: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    evaluations = [row["evaluation"] for row in traces]

    def total(name: str) -> int:
        return sum(int(row.get(name) or 0) for row in traces)

    rubric_version = int(evaluations[0].get("rubric_version", 2)) if evaluations else 2
    call_rows = list(calls or ())
    agent_tokens = 0
    reasoning_values: list[int] = []
    for call in call_rows:
        usage = call.get("usage")
        if isinstance(usage, Mapping):
            agent_tokens += int(usage.get("prompt_tokens") or 0) + int(
                usage.get("completion_tokens") or 0
            )
            reasoning_values.append(int(usage.get("reasoning_tokens") or 0))

    metrics: dict[str, Any] = {
        "arm": arm,
        "protocol": ACTION_PROTOCOL,
        "agent_history_protocol": AGENT_HISTORY_PROTOCOL,
        "agent_protocol_version": AGENT_PROTOCOL_VERSION,
        "probes_total": len(traces),
        "probes_passed": sum(bool(row["evaluation"]["success"]) for row in traces),
        "fields_correct": sum(row["correct_field_count"] for row in evaluations),
        "field_statuses": {
            str(row.get("probe_id") or index): item["field_statuses"]
            for index, (row, item) in enumerate(zip(traces, evaluations))
        },
        "manual_review_fields": [
            {
                "probe_id": row.get("probe_id"),
                "fields": item.get("manual_review_fields") or [],
            }
            for row, item in zip(traces, evaluations)
            if item.get("manual_review_fields")
        ],
        "incorrect_fields": [
            {"probe_id": row.get("probe_id"), "fields": item["incorrect_fields"]}
            for row, item in zip(traces, evaluations)
            if item["incorrect_fields"]
        ],
        "forbidden_current_fields": [
            {
                "probe_id": row.get("probe_id"),
                "fields": item["forbidden_current_fields"],
            }
            for row, item in zip(traces, evaluations)
            if item["forbidden_current_fields"]
        ],
        "action_count": total("action_count"),
        "invalid_action_count": total("invalid_action_count"),
        "repeat_count": total("repeat_count"),
        "termination_reasons": [row["termination_reason"] for row in traces],
        "payload_sha256_by_step": {
            str(row.get("probe_id") or index): [
                step["payload_sha256"] for step in row["steps"]
            ]
            for index, row in enumerate(traces)
        },
        "memory_injection_tokens": total("memory_injection_tokens"),
        "memory_injected_item_count": total("memory_injected_item_count"),
        "memory_injection_omitted_count": total("memory_injection_omitted_count"),
        "context_overflow_count": total("context_overflow_count"),
        "tokens": {
            "agent": agent_tokens,
            "reasoning": {
                "total": sum(reasoning_values),
                "median_per_probe": (
                    float(statistics.median(reasoning_values))
                    if reasoning_values
                    else 0.0
                ),
                "max": max(reasoning_values) if reasoning_values else 0,
            },
            "memory_llm": None,
        },
        "costs": {
            "cost_usd": round(float(cost_usd), 8),
            "cost_scope": "agent_only",
            "memory_cost_status": "not_applicable",
        },
        "self_test": mode == "offline",
    }
    if rubric_version == 3:
        # v3 metrics replace manual_review (which cannot occur) with the
        # canonical-unknown accounting; legacy v2 structure is unchanged.
        metrics.pop("manual_review_fields", None)
        metrics["unknown_fields"] = [
            {
                "probe_id": row.get("probe_id"),
                "fields": item.get("unknown_fields") or [],
            }
            for row, item in zip(traces, evaluations)
            if item.get("unknown_fields")
        ]
        metrics["rubric_version"] = 3
    hook_rows = [
        record
        for row in traces
        for record in (row.get("hook_events") or ())
        if isinstance(record, Mapping)
    ]
    if hook_rows:
        by_event: dict[str, int] = {}
        for record in hook_rows:
            event_name = str(record.get("event") or "")
            by_event[event_name] = by_event.get(event_name, 0) + 1
        metrics["hook_events"] = {
            "total": len(hook_rows),
            "blocked": sum(record.get("status") == "blocked" for record in hook_rows),
            "errors": sum(record.get("status") == "error" for record in hook_rows),
            "by_event": by_event,
        }
    judge_blocks = [
        item.get("judge")
        for item in evaluations
        if isinstance(item.get("judge"), Mapping)
    ]
    if judge_blocks:
        upgraded = 0
        for block in judge_blocks:
            for verdict_info in (block.get("fields") or {}).values():
                if (
                    isinstance(verdict_info, Mapping)
                    and verdict_info.get("verdict") == "correct"
                    and verdict_info.get("literal_status") == "incorrect"
                ):
                    upgraded += 1
        metrics["judge"] = {
            "calls": sum(int(block.get("calls") or 0) for block in judge_blocks),
            "fields_adjudicated": sum(
                len(block.get("fields") or {}) for block in judge_blocks
            ),
            "upgraded": upgraded,
            "errors": sum(len(block.get("errors") or {}) for block in judge_blocks),
            # Same probes scored without the judge (deterministic literal
            # match only), so the judge's contribution is visible per arm.
            "literal_probes_passed": sum(
                bool((item.get("literal") or {}).get("success"))
                for item in evaluations
                if isinstance(item.get("judge"), Mapping)
            ),
            "judged_probes_passed": sum(
                bool(item.get("success"))
                for item in evaluations
                if isinstance(item.get("judge"), Mapping)
            ),
            "literal_fields_correct": sum(
                int((item.get("literal") or {}).get("correct_field_count") or 0)
                for item in evaluations
                if isinstance(item.get("judge"), Mapping)
            ),
            "cost_usd": round(
                sum(float(block.get("cost_usd") or 0.0) for block in judge_blocks), 8
            ),
        }
    if budget_guard is not None:
        metrics["budget_guard"] = dict(budget_guard)
        metrics["provider_calls"] = len(call_rows)
    if memory_stats is not None:
        metrics["memory_extraction"] = dict(memory_stats)
        metrics["costs"]["memory_cost_status"] = "unmetered_calls_capped"
    if (
        arm
        in (
            "reme",
            "hindsight",
            "cognee",
            "ledgermind",
            "claude_mem",
            "honcho",
            "graphiti",
            "supermemory",
            "memobase",
        )
        and memory_stats is not None
    ):
        # Additive reme split (finding F4): the guard's spent USD
        # already includes memory settled via record_cost from the
        # metering proxy, so agent+judge is the remainder. The
        # agent/judge split and cost_scope are finalized below.
        # LedgerMind joins the split with its own honest status: muse
        # money settles from the gateway route ledger (telescope), but
        # the jev leg bypasses the gateway by pinned product design and
        # is booked from telemetry reported_cost — not a uniform
        # metered_proxy. Completeness rides on
        # memory_stats["metering_complete"].
        memory_cost = float(memory_stats.get("extraction_cost_usd") or 0.0)
        metrics["costs"]["memory_cost_usd"] = round(memory_cost, 8)
        metrics["costs"]["agent_and_judge_cost_usd"] = round(
            float(cost_usd) - memory_cost, 8
        )
        metrics["costs"]["memory_cost_status"] = (
            "metered_gateway_jev_telemetry" if arm == "ledgermind" else "metered_proxy"
        )
    if arm == "langmem" and memory_stats is not None:
        # LangMem manager generations settle through the arm guard via the
        # in-process counting-only GenerationGate (same as mem0
        # extraction), so the guard's spent USD already includes them.
        memory_cost = float(memory_stats.get("extraction_cost_usd") or 0.0)
        metrics["costs"]["memory_cost_usd"] = round(memory_cost, 8)
        metrics["costs"]["agent_and_judge_cost_usd"] = round(
            float(cost_usd) - memory_cost, 8
        )
        metrics["costs"]["memory_cost_status"] = "metered_generation_gate"
    # Split the guard total into its parts. ``cost_usd`` stays the guard
    # total (compat for audit_bundle/tables, and it is the only figure
    # that includes judge/memory settle), while ``cost_agent_usd`` /
    # ``cost_judge_usd`` carry the agent-only and judge-only shares
    # (metered memory, where present, is ``memory_cost_usd`` above).
    # ROI consumers must read ``cost_agent_usd``. ``cost_scope`` states
    # truthfully what the total covers for this arm.
    judge_cost = round(
        sum(float(block.get("cost_usd") or 0.0) for block in judge_blocks), 8
    )
    has_metered_memory = "memory_cost_usd" in metrics["costs"]
    metered_memory_cost = float(metrics["costs"].get("memory_cost_usd") or 0.0)
    agent_cost = round(
        max(
            0.0,
            float(cost_usd)
            - judge_cost
            - (metered_memory_cost if has_metered_memory else 0.0),
        ),
        8,
    )
    metrics["costs"]["cost_agent_usd"] = agent_cost
    metrics["costs"]["cost_judge_usd"] = judge_cost
    scope_parts = ["agent"]
    if judge_blocks:
        scope_parts.append("judge")
    if has_metered_memory:
        scope_parts.append("metered_memory")
    metrics["costs"]["cost_scope"] = (
        "_and_".join(scope_parts) if len(scope_parts) > 1 else "agent_only"
    )
    return metrics


def write_bundle(
    bundle_dir: str | Path,
    *,
    manifest: Mapping[str, Any],
    metrics: Mapping[str, Any],
    probes: Sequence[Mapping[str, Any]],
    calls: Sequence[Mapping[str, Any]],
) -> Path:
    target = Path(bundle_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (target / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for filename, rows in (("probes.jsonl", probes), ("calls.jsonl", calls)):
        (target / filename).write_text(
            "".join(compact_json(row) + "\n" for row in rows), encoding="utf-8"
        )
    return target


def verify_action_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Lightweight verifier for the action-task bundle layout."""

    target = Path(bundle_dir)
    errors: list[str] = []
    for name in BUNDLE_FILES:
        if not (target / name).is_file():
            errors.append(f"missing {name}")
    if errors:
        return {"ok": False, "errors": errors}
    try:
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        metrics = json.loads((target / "metrics.json").read_text(encoding="utf-8"))
        # JSONL records are separated by \n only; str.splitlines() would
        # also split on U+2028/U+2029 inside frozen tool-result strings.
        probes = [
            json.loads(line)
            for line in (target / "probes.jsonl")
            .read_text(encoding="utf-8")
            .split("\n")
            if line.strip()
        ]
        calls = [
            json.loads(line)
            for line in (target / "calls.jsonl").read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
    except (ValueError, OSError) as exc:
        return {"ok": False, "errors": [f"invalid bundle JSON: {exc}"]}
    required = (
        "protocol",
        "protocol_version",
        "agent_history_protocol",
        "agent_protocol_version",
        "task_digest",
        "action_catalog_digest",
        "system_prompt_digest",
        "assertion_rubric_digest",
        "sessions_sha256",
        "rubric_sha256",
        "task_derived",
    )
    errors.extend(f"manifest missing {key}" for key in required if key not in manifest)
    if manifest.get("protocol") != ACTION_PROTOCOL:
        errors.append("unexpected action-task protocol label")
    # Protocol v4 (legacy corpus v1 / rubric v2 bundles) and v5 (current:
    # rubric v3, and new runs of the legacy corpus) are both verifiable;
    # rubric v3 is only valid under protocol v5. Pre-v5 manifests carry no
    # rubric_version and are read as legacy rubric v2.
    protocol_version = manifest.get("protocol_version")
    agent_protocol_version = manifest.get("agent_protocol_version")
    if protocol_version not in {LEGACY_PROTOCOL_VERSION, ACTION_PROTOCOL_VERSION}:
        errors.append("unexpected action-task protocol version")
    if agent_protocol_version != protocol_version:
        errors.append("unexpected agent protocol version")
    expected_history = {
        LEGACY_PROTOCOL_VERSION: LEGACY_AGENT_HISTORY_PROTOCOL,
        ACTION_PROTOCOL_VERSION: AGENT_HISTORY_PROTOCOL,
    }.get(protocol_version)  # type: ignore[arg-type]
    if (
        expected_history is not None
        and manifest.get("agent_history_protocol") != expected_history
    ):
        errors.append("unexpected agent history protocol")
    rubric_version = manifest.get("rubric_version")
    if rubric_version is None:
        rubric_version = 2
        if protocol_version == ACTION_PROTOCOL_VERSION:
            errors.append("v5 manifest missing rubric_version")
    if rubric_version not in {2, 3}:
        errors.append("unexpected rubric version")
    elif rubric_version == 3 and protocol_version != ACTION_PROTOCOL_VERSION:
        errors.append("rubric v3 requires protocol v5")
    elif rubric_version == 3:
        for row in probes:
            statuses = (row.get("evaluation") or {}).get("field_statuses") or {}
            if "manual_review" in statuses.values():
                errors.append("manual_review status forbidden in rubric v3")
                break
    for call in calls:
        call_version = call.get("agent_protocol_version")
        if call_version is not None and call_version != agent_protocol_version:
            errors.append("call agent_protocol_version disagrees with manifest")
            break
    if metrics.get("probes_total") != len(probes):
        errors.append("metrics probes_total does not match probes.jsonl")
    if any("conversation" not in row for row in probes):
        errors.append("a probe row has no conversation")

    # Additive hook checks (protocol stays v5): only branches on hook keys, so
    # legacy v4/v5 bundles without hooks verify exactly as before.
    hook_events_allowed = {
        "session_start",
        "memory_recalled",
        "pre_tool_call",
        "post_tool_call",
        "provider_error",
        "session_end",
    }
    hex_digest = re.compile(r"^[0-9a-f]{64}$")
    if "hooks" in manifest or "hooks_file_sha256" in manifest:
        digest_value = manifest.get("hooks_file_sha256")
        if digest_value is not None and not (
            isinstance(digest_value, str) and hex_digest.match(digest_value)
        ):
            errors.append("manifest hooks_file_sha256 is not a 64-hex digest")
        manifest_hooks = manifest.get("hooks")
        if manifest_hooks is not None:
            if not isinstance(manifest_hooks, list):
                errors.append("manifest hooks is not a list")
            else:
                seen_hook_ids: set[str] = set()
                for entry in manifest_hooks:
                    if not isinstance(entry, Mapping):
                        errors.append("manifest hook entry is not an object")
                        continue
                    for key in ("id", "event", "match", "command"):
                        if key not in entry:
                            errors.append(f"manifest hook entry missing {key}")
                    hook_id = entry.get("id")
                    if isinstance(hook_id, str):
                        if hook_id in seen_hook_ids:
                            errors.append(f"manifest duplicate hook id {hook_id}")
                        seen_hook_ids.add(hook_id)
                    if entry.get("event") not in hook_events_allowed:
                        errors.append("manifest hook entry has unknown event")
                    timeout_value = entry.get("timeout_s")
                    if timeout_value is not None and (
                        isinstance(timeout_value, bool)
                        or not isinstance(timeout_value, (int, float))
                        or not timeout_value > 0
                    ):
                        errors.append("manifest hook timeout_s must be > 0")
                    script_digest = entry.get("script_sha256")
                    if script_digest is not None and not (
                        isinstance(script_digest, str)
                        and hex_digest.match(script_digest)
                    ):
                        errors.append(
                            "manifest hook script_sha256 is not a 64-hex digest"
                        )
    # Additive mem0 checks (protocol stays v5): only branch on mem0 keys, so
    # bundles without the mem0 arm verify exactly as before.
    if "mem0_file_sha256" in manifest:
        digest_value = manifest.get("mem0_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest mem0_file_sha256 is not a 64-hex digest")
        config_digest = manifest.get("mem0_config_digest")
        if config_digest is not None:
            core = (
                config_digest[len("sha256:") :]
                if isinstance(config_digest, str)
                and config_digest.startswith("sha256:")
                else config_digest
            )
            if not (isinstance(core, str) and hex_digest.match(core)):
                errors.append("manifest mem0_config_digest is not a sha256 digest")
        version_value = manifest.get("mem0ai_version")
        if version_value is not None and not isinstance(version_value, str):
            errors.append("manifest mem0ai_version is not a string")
        mem0_block = manifest.get("mem0")
        if mem0_block is not None and not isinstance(mem0_block, Mapping):
            errors.append("manifest mem0 is not an object")
    # Additive reme checks: only branch on reme keys, so bundles
    # without the reme arm verify exactly as before.
    if "reme_file_sha256" in manifest:
        digest_value = manifest.get("reme_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest reme_file_sha256 is not a 64-hex digest")
        config_digest = manifest.get("reme_config_digest")
        if config_digest is not None:
            core = (
                config_digest[len("sha256:") :]
                if isinstance(config_digest, str)
                and config_digest.startswith("sha256:")
                else config_digest
            )
            if not (isinstance(core, str) and hex_digest.match(core)):
                errors.append("manifest reme_config_digest is not a sha256 digest")
        reme_block = manifest.get("reme")
        if reme_block is not None and not isinstance(reme_block, Mapping):
            errors.append("manifest reme is not an object")
    # Additive hindsight checks: only branch on hindsight keys, so
    # bundles without the hindsight arm verify exactly as before.
    if "hindsight_file_sha256" in manifest:
        digest_value = manifest.get("hindsight_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest hindsight_file_sha256 is not a 64-hex digest")
        for digest_key in ("hindsight_config_digest", "hindsight_plugin_sha256"):
            config_digest = manifest.get(digest_key)
            if config_digest is not None:
                core = (
                    config_digest[len("sha256:") :]
                    if isinstance(config_digest, str)
                    and config_digest.startswith("sha256:")
                    else config_digest
                )
                if not (isinstance(core, str) and hex_digest.match(core)):
                    errors.append(f"manifest {digest_key} is not a sha256 digest")
        hindsight_block = manifest.get("hindsight")
        if hindsight_block is not None and not isinstance(hindsight_block, Mapping):
            errors.append("manifest hindsight is not an object")
    # Additive cognee checks: only branch on cognee keys, so bundles
    # without the cognee arm verify exactly as before.
    if "cognee_file_sha256" in manifest:
        digest_value = manifest.get("cognee_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest cognee_file_sha256 is not a 64-hex digest")
        for digest_key in (
            "cognee_config_digest",
            "cognee_plugin_sha256",
            "cognee_image_digest",
        ):
            config_digest = manifest.get(digest_key)
            if config_digest is not None:
                core = (
                    config_digest[len("sha256:") :]
                    if isinstance(config_digest, str)
                    and config_digest.startswith("sha256:")
                    else config_digest
                )
                if not (isinstance(core, str) and hex_digest.match(core)):
                    errors.append(f"manifest {digest_key} is not a sha256 digest")
        cognee_block = manifest.get("cognee")
        if cognee_block is not None and not isinstance(cognee_block, Mapping):
            errors.append("manifest cognee is not an object")
    # Additive honcho checks: only branch on honcho keys, so bundles
    # without the honcho arm verify exactly as before.
    if "honcho_file_sha256" in manifest:
        digest_value = manifest.get("honcho_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest honcho_file_sha256 is not a 64-hex digest")
        for digest_key in (
            "honcho_config_digest",
            "honcho_plugin_sha256",
            "honcho_image_digest",
        ):
            config_digest = manifest.get(digest_key)
            if config_digest is not None:
                core = (
                    config_digest[len("sha256:") :]
                    if isinstance(config_digest, str)
                    and config_digest.startswith("sha256:")
                    else config_digest
                )
                if not (isinstance(core, str) and hex_digest.match(core)):
                    errors.append(f"manifest {digest_key} is not a sha256 digest")
        honcho_block = manifest.get("honcho")
        if honcho_block is not None and not isinstance(honcho_block, Mapping):
            errors.append("manifest honcho is not an object")
    # Additive langmem checks: only branch on langmem keys, so bundles
    # without the langmem arm verify exactly as before.
    if "langmem_file_sha256" in manifest:
        digest_value = manifest.get("langmem_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest langmem_file_sha256 is not a 64-hex digest")
        config_digest = manifest.get("langmem_config_digest")
        if config_digest is not None:
            core = (
                config_digest[len("sha256:") :]
                if isinstance(config_digest, str)
                and config_digest.startswith("sha256:")
                else config_digest
            )
            if not (isinstance(core, str) and hex_digest.match(core)):
                errors.append("manifest langmem_config_digest is not a sha256 digest")
        version_value = manifest.get("langmem_version")
        if version_value is not None and not isinstance(version_value, str):
            errors.append("manifest langmem_version is not a string")
        langmem_block = manifest.get("langmem")
        if langmem_block is not None and not isinstance(langmem_block, Mapping):
            errors.append("manifest langmem is not an object")
    # Additive supermemory checks: only branch on supermemory keys, so
    # bundles without the supermemory arm verify exactly as before.
    if "supermemory_file_sha256" in manifest:
        digest_value = manifest.get("supermemory_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest supermemory_file_sha256 is not a 64-hex digest")
        for digest_key in ("supermemory_config_digest", "supermemory_plugin_sha256"):
            config_digest = manifest.get(digest_key)
            if config_digest is not None:
                core = (
                    config_digest[len("sha256:") :]
                    if isinstance(config_digest, str)
                    and config_digest.startswith("sha256:")
                    else config_digest
                )
                if not (isinstance(core, str) and hex_digest.match(core)):
                    errors.append(f"manifest {digest_key} is not a sha256 digest")
        supermemory_block = manifest.get("supermemory")
        if supermemory_block is not None and not isinstance(supermemory_block, Mapping):
            errors.append("manifest supermemory is not an object")
    # Additive memobase checks: only branch on memobase keys, so bundles
    # without the memobase arm verify exactly as before.
    if "memobase_file_sha256" in manifest:
        digest_value = manifest.get("memobase_file_sha256")
        if not (isinstance(digest_value, str) and hex_digest.match(digest_value)):
            errors.append("manifest memobase_file_sha256 is not a 64-hex digest")
        config_digest = manifest.get("memobase_config_digest")
        if config_digest is not None:
            core = (
                config_digest[len("sha256:") :]
                if isinstance(config_digest, str)
                and config_digest.startswith("sha256:")
                else config_digest
            )
            if not (isinstance(core, str) and hex_digest.match(core)):
                errors.append("manifest memobase_config_digest is not a sha256 digest")
        version_value = manifest.get("memobase_version")
        if version_value is not None and not isinstance(version_value, str):
            errors.append("manifest memobase_version is not a string")
        memobase_block = manifest.get("memobase")
        if memobase_block is not None and not isinstance(memobase_block, Mapping):
            errors.append("manifest memobase is not an object")
    # Additive semantic-judge checks (protocol stays v5, rubric stays v3):
    # only branch on the manifest judge block / per-probe judge keys, so
    # literal bundles verify exactly as before.
    if "judge" in manifest:
        from .session_action_judge import JUDGE_VERSION, SEMANTIC_SCORING_SCOPE

        judge_block = manifest.get("judge")
        if not isinstance(judge_block, Mapping):
            errors.append("manifest judge is not an object")
        else:
            digest_value = judge_block.get("prompt_digest")
            core = (
                digest_value[len("sha256:") :]
                if isinstance(digest_value, str) and digest_value.startswith("sha256:")
                else digest_value
            )
            if not (isinstance(core, str) and hex_digest.match(core)):
                errors.append("manifest judge prompt_digest is not a sha256 digest")
            if judge_block.get("version") != JUDGE_VERSION:
                errors.append("manifest judge version disagrees with the judge")
        for row in probes:
            evaluation = row.get("evaluation") or {}
            if "judge" not in evaluation:
                if evaluation.get("scoring_scope") == SEMANTIC_SCORING_SCOPE:
                    errors.append("semantic scoring_scope without a judge block")
                continue
            if evaluation.get("scoring_scope") != SEMANTIC_SCORING_SCOPE:
                errors.append("judge block without semantic scoring_scope")
            probe_judge = evaluation.get("judge")
            if not isinstance(probe_judge, Mapping):
                errors.append("evaluation judge is not an object")
                continue
            if probe_judge.get("version") != JUDGE_VERSION:
                errors.append("evaluation judge version disagrees with the judge")
            statuses = evaluation.get("field_statuses") or {}
            judged_fields = list((probe_judge.get("fields") or {}).keys()) + list(
                (probe_judge.get("errors") or {}).keys()
            )
            for judged in judged_fields:
                if judged not in statuses:
                    errors.append("judge verdict for a field outside field_statuses")
                elif statuses.get(judged) == "unknown":
                    errors.append("judge verdict for an unknown field")
    for row in probes:
        records: dict[int, Mapping[str, Any]] = {}
        if "hook_events" in row:
            trace_hooks = row.get("hook_events")
            if not isinstance(trace_hooks, list):
                errors.append("trace hook_events is not a list")
                trace_hooks = []
            previous_seq: int | None = None
            for record in trace_hooks:
                if not isinstance(record, Mapping):
                    errors.append("trace hook record is not an object")
                    continue
                for key in ("seq", "hook_id", "event", "status"):
                    if key not in record:
                        errors.append(f"trace hook record missing {key}")
                seq_value = record.get("seq")
                if isinstance(seq_value, int) and not isinstance(seq_value, bool):
                    if previous_seq is not None and seq_value <= previous_seq:
                        errors.append("trace hook seq is not strictly increasing")
                    previous_seq = seq_value
                    records[seq_value] = record
                else:
                    errors.append("trace hook seq is not an integer")
                if record.get("event") not in hook_events_allowed:
                    errors.append("trace hook record has unknown event")
                if record.get("status") not in {"ok", "blocked", "error"}:
                    errors.append("trace hook record has unknown status")
        for step in row.get("steps") or ():
            if not isinstance(step, Mapping):
                continue
            linked: list[Mapping[str, Any]] = []
            if "hook_event_seqs" in step:
                seqs = step.get("hook_event_seqs")
                if not isinstance(seqs, list):
                    errors.append("step hook_event_seqs is not a list")
                    seqs = []
                for seq_value in seqs:
                    record = (
                        records.get(seq_value) if isinstance(seq_value, int) else None
                    )
                    if record is None:
                        errors.append(
                            "step hook_event_seqs references a missing hook record"
                        )
                    else:
                        linked.append(record)
            diagnostic = step.get("diagnostic_code")
            if diagnostic == "hook_blocked":
                if not any(
                    record.get("event") == "pre_tool_call"
                    and record.get("status") == "blocked"
                    and record.get("decision") == "block"
                    for record in linked
                ):
                    errors.append(
                        "hook_blocked step without a blocked pre_tool_call record"
                    )
                if not (
                    step.get("accepted") is False
                    and step.get("terminal") is False
                    and step.get("state_changed") is False
                ):
                    errors.append("hook_blocked step must be a synthetic reject")
            elif diagnostic == "hook_error":
                if not any(
                    record.get("event") == "pre_tool_call"
                    and record.get("status") == "error"
                    for record in linked
                ):
                    errors.append(
                        "hook_error step without an error pre_tool_call record"
                    )
                if not (
                    step.get("accepted") is False
                    and step.get("terminal") is False
                    and step.get("state_changed") is False
                ):
                    errors.append("hook_error step must be a synthetic reject")
    return {"ok": not errors, "errors": errors}

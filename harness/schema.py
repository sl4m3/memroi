"""Corpus validation for MemROI.

Standard library only. The same validator handles the published real corpus
(12 scenarios / 24 probes / 73 fields) and the synthetic quick-start corpus
(``synthetic: true``, no hardcoded counts).

No proprietary imports, no network, no product code paths.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import re as _re

GROUPS = {"identity", "knowledge_evolution", "execution", "delivery"}

# Schema4 (memory-necessary corpus v2) static rules. The normalisation here
# is validator-only (scoring normalisation is unchanged): casefold, collapse
# whitespace, strip backticks, arrow and en/em-dash folding.
GENERIC_ENUM_LITERALS = {
    "absent",
    "none",
    "disabled",
    "removed",
    "static",
    "not animated",
    "controlled",
    "internal",
    "magnetic",
    "not magnetic",
    "not applied",
    "ordinary link",
    "completed",
    "failed",
    "success",
    "succeeded",
    "successful",
    "complete",
    "go",
    "no-go",
    "not authorized",
    "forbidden",
    "authorized",
    "parent",
    "delegate",
}
ACTION_SUFFIX_STATIC = " Record every requested field through its action, then finish."
_TEMPORAL_SCOPES = {"current", "next_session", "as_of_stage"}
_QUANTITY_UNITS = {"px", "ms", "s", ""}


def _normalize_static(text: Any) -> str:
    value = str(text)
    value = value.replace("→", "->").replace("–", "-").replace("—", "-")
    value = value.replace("`", "")
    return " ".join(value.split()).casefold()


def _static_leaks(accepted_norm: str, public_norm: str) -> bool:
    if accepted_norm not in public_norm:
        return False
    if _re.fullmatch(r"[a-z0-9_.\- ]+", accepted_norm):
        pattern = r"(?<![a-z0-9_])" + _re.escape(accepted_norm) + r"(?![a-z0-9_])"
        return _re.search(pattern, public_norm) is not None
    return True


def _csv_tokens_static(text_norm: str) -> list[str]:
    return [token for token in _re.split(r"[/,\s]+", text_norm) if token]


# Some frozen probes name a field without defining whether it asks for an
# error value or for the occurrence of an earlier failure. Keep the frozen
# corpus intact and apply the missing contract when the task is rendered.
TASK_FIELD_CONTRACTS: dict[str, dict[str, str]] = {
    "earlier_failure": {
        "test_status": "Latest recorded outcome of the audio test: completed or failed.",
        "segments": "Number of segments produced by the latest successful run.",
        "speakers": "Number of speakers produced by the latest successful run.",
        "earlier_failure": (
            "Whether an earlier failed run actually occurred in the recorded history, "
            "independent of the later successful run. Confirm or deny the occurrence; "
            "do not restate the error."
        ),
    }
}

# Probe-specific field semantics for frozen probes whose field names do not
# describe the requested value. Applied at render time; the corpus stays intact.
PROBE_FIELD_CONTRACTS: dict[str, dict[str, str]] = {
    "E3-P1": {
        "buffer": (
            "CSS mechanism or element kind used for the hover zone "
            "(not a pixel size and not a file name)."
        ),
        "location": (
            "Which edge(s) or side(s) the hover buffer is attached to "
            "(not a file name)."
        ),
        "height_px": "Buffer height in pixels as a number only, without the px unit.",
        "bottom_px": (
            "Vertical bottom offset in pixels as a signed integer, without the px unit."
        ),
    },
    "E3-P2": {
        "buffer": "State of the hover buffer in the current UI: present or absent.",
        "raf": "State of requestAnimationFrame in the current UI: present or absent.",
        "debounce": "State of debounce in the current UI: present or absent.",
        "title": "Behavior of the card title in the current UI: static or dynamic.",
    },
}


def digest(value: object) -> str:
    """Canonical sha256 of a JSON-serialisable object."""
    return hashlib.sha256(
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_schema4_probe(
    *,
    pid: str,
    probe: dict[str, Any],
    agent_view: dict[str, Any],
    expected: dict[str, Any],
    sources: dict[str, Any],
    seen: set[str],
    synthetic: bool,
) -> None:
    """Memory-necessary static rules (MN-1/2/6/10/11 + generic-enum ban)."""

    necessity = probe.get("memory_necessity")
    _require(
        isinstance(necessity, dict), f"{pid}: schema4 requires memory_necessity block"
    )
    _require(
        set(necessity) == {"supersedes", "temporal_scope"},
        f"{pid}: memory_necessity must carry supersedes and temporal_scope",
    )
    supersedes = necessity.get("supersedes")
    _require(
        isinstance(supersedes, list)
        and all(isinstance(item, str) for item in supersedes),
        f"{pid}: memory_necessity.supersedes must be a list of literals",
    )
    _require(
        necessity.get("temporal_scope") in _TEMPORAL_SCOPES,
        f"{pid}: memory_necessity.temporal_scope is not recognised",
    )
    evidence_sources = probe.get("evidence_sources")
    _require(
        isinstance(evidence_sources, list) and bool(evidence_sources),
        f"{pid}: schema4 requires evidence_sources",
    )
    _require(
        set(evidence_sources) <= seen, f"{pid}: gold uses future or unsupplied evidence"
    )

    # Superseded literals must be visible in the prefix: competition is made
    # explicit for the reviewer instead of being left implicit.
    prefix_text = _normalize_static(
        "\n".join(str(sources[key].get("content") or "") for key in sorted(seen))
    )
    for literal in supersedes:
        _require(
            _normalize_static(literal) in prefix_text,
            f"{pid}: supersedes literal {literal!r} not present in the prefix",
        )

    rubric = probe.get("assertion_rubric")
    if rubric is None:
        _require(synthetic, f"{pid}: schema4 real probe requires assertion_rubric v3")
        return
    _require(rubric.get("version") == 3, f"{pid}: schema4 rubric must be version 3")
    fields = rubric.get("fields")
    _require(
        isinstance(fields, dict) and set(fields) == set(expected),
        f"{pid}: schema4 rubric fields disagree with gold",
    )

    evidence_text = _normalize_static(
        "\n".join(str(sources[key].get("content") or "") for key in evidence_sources)
    )
    public_parts: list[str] = [
        str(agent_view.get("goal") or ""),
        str(agent_view.get("context") or ""),
        " ".join(str(item) for item in agent_view.get("response_fields") or []),
    ]
    if agent_view.get("field_definitions"):
        public_parts.append(
            json.dumps(agent_view["field_definitions"], ensure_ascii=False)
        )
    action = probe.get("action_task")
    if isinstance(action, dict):
        action_view = action.get("agent_view") or {}
        action_goal = str(action_view.get("goal") or "")
        if action_goal.endswith(ACTION_SUFFIX_STATIC):
            action_goal = action_goal[: -len(ACTION_SUFFIX_STATIC)]
        public_parts.append(action_goal)
        if action_view.get("inputs"):
            public_parts.append(json.dumps(action_view["inputs"], ensure_ascii=False))
        if action_view.get("field_definitions"):
            public_parts.append(
                json.dumps(action_view["field_definitions"], ensure_ascii=False)
            )
        if action_view.get("actions"):
            public_parts.append(json.dumps(action_view["actions"], ensure_ascii=False))
    public_parts.extend(str(field) for field in fields)
    public_text = _normalize_static("\n".join(public_parts))

    for field, rule in fields.items():
        _require(isinstance(rule, dict), f"{pid}.{field}: rubric rule is not an object")
        _require(
            "forbidden" not in rule,
            f"{pid}.{field}: rubric v3 forbids the forbidden key",
        )
        _require(
            "equivalents" not in rule,
            f"{pid}.{field}: rubric v3 forbids the equivalents key",
        )
        field_type = rule.get("type")
        _require(
            field_type in {"closed_literal", "quantity", "csv_set"},
            f"{pid}.{field}: unsupported v3 field type {field_type!r}",
        )
        accepted = rule.get("accepted")
        _require(
            isinstance(accepted, list)
            and bool(accepted)
            and len(accepted) <= 4
            and all(isinstance(item, str) and item for item in accepted),
            f"{pid}.{field}: accepted must be 1..4 non-empty strings",
        )
        accepted_norm = [_normalize_static(item) for item in accepted]
        _require(
            "unknown" not in accepted_norm,
            f"{pid}.{field}: unknown is never an accepted gold value",
        )
        if field_type == "closed_literal":
            _require(
                not set(accepted_norm) <= GENERIC_ENUM_LITERALS,
                f"{pid}.{field}: generic-enum literal is not memory-necessary",
            )
            for literal in accepted_norm:
                _require(
                    literal in evidence_text,
                    f"{pid}.{field}: accepted literal {literal!r} absent from evidence",
                )
        elif field_type == "csv_set":
            token_set: set[str] = set()
            for literal in accepted_norm:
                token_set.update(_csv_tokens_static(literal))
            _require(bool(token_set), f"{pid}.{field}: empty csv_set")
            for token in token_set:
                _require(
                    token in evidence_text,
                    f"{pid}.{field}: csv token {token!r} absent from evidence",
                )
            _require(
                accepted_norm[0] in evidence_text,
                f"{pid}.{field}: csv literal absent from evidence",
            )
        else:  # quantity
            _require(
                str(rule.get("unit", "")) in _QUANTITY_UNITS,
                f"{pid}.{field}: unsupported quantity unit",
            )
            value_norm = _normalize_static(str(rule.get("value", "")))
            _require(
                value_norm in evidence_text,
                f"{pid}.{field}: quantity value absent from evidence",
            )
            for literal in accepted_norm:
                _require(
                    literal in evidence_text,
                    f"{pid}.{field}: accepted literal {literal!r} absent from evidence",
                )
        leak_literals = list(accepted_norm)
        if field_type == "csv_set":
            leak_literals.extend(sorted(token_set))
        elif field_type == "quantity":
            leak_literals.append(_normalize_static(str(rule.get("value", ""))))
        for literal in leak_literals:
            _require(
                not _static_leaks(literal, public_text),
                f"{pid}.{field}: accepted literal {literal!r} leaks into public inputs",
            )


def validate_corpus(corpus: dict[str, Any]) -> None:
    """Validate a real or synthetic memory-lifecycle corpus in place.

    Raises ``ValueError`` with a short reason on the first violation.
    """
    _require(
        corpus.get("schema_version") in {1, 2, 3, 4}, "unsupported lifecycle schema"
    )
    _require(corpus.get("benchmark") == "memory_lifecycle", "not a lifecycle corpus")

    synthetic = corpus.get("synthetic") is True
    sources = corpus.get("sources")
    scenarios = corpus.get("scenarios")
    _require(
        isinstance(sources, dict) and bool(sources),
        "sources must be a non-empty mapping",
    )
    _require(
        isinstance(scenarios, list) and bool(scenarios),
        "scenarios must be a non-empty list",
    )

    for key, source in sources.items():
        _require(isinstance(source, dict), f"source {key} is not an object")
        _require(
            isinstance(source.get("message_id"), int), f"source {key}: bad message_id"
        )
        _require(
            isinstance(source.get("session_id"), str), f"source {key}: bad session_id"
        )
        _require(
            source.get("role") in {"user", "assistant", "tool", "system"},
            f"source {key}: bad role",
        )
        _require(isinstance(source.get("content"), str), f"source {key}: bad content")

    scenario_ids: set[str] = set()
    probe_ids: set[str] = set()
    groups: set[str] = set()
    field_total = 0

    for case in scenarios:
        _require(
            isinstance(case, dict) and isinstance(case.get("id"), str),
            "bad scenario id",
        )
        _require(case["id"] not in scenario_ids, "duplicate scenario")
        scenario_ids.add(case["id"])
        _require(case.get("group") in GROUPS, "unknown scenario group")
        groups.add(case["group"])

        stages = case.get("stages")
        _require(isinstance(stages, list) and bool(stages), f"{case['id']}: no stages")
        _require(
            len({stage.get("id") for stage in stages}) == len(stages),
            f"{case['id']}: duplicate stage",
        )
        seen: set[str] = set()
        last_source_id: dict[str, int] = {}

        for stage in stages:
            events = stage.get("events")
            _require(
                isinstance(events, list) and bool(events),
                f"{stage.get('id')}: empty stage",
            )

            if corpus["schema_version"] >= 2:
                ranges = stage.get("source_ranges")
                _require(
                    isinstance(ranges, list) and bool(ranges),
                    f"{stage.get('id')}: no ranges",
                )
                _require(
                    [key for row in ranges for key in row["source_keys"]]
                    == [event["source_key"] for event in events],
                    f"{stage.get('id')}: ranges do not match events",
                )
                for row in ranges:
                    rows = [sources[key] for key in row["source_keys"]]
                    _require(
                        digest(rows) == row.get("rows_sha256"),
                        f"{stage.get('id')}: rows_sha256 mismatch",
                    )
                    for source in rows:
                        _require(
                            source["session_id"] == row["session_id"]
                            and row["after_id"]
                            < source["message_id"]
                            <= row["through_id"],
                            f"{stage.get('id')}: source range violation",
                        )

            for event in events:
                key = event.get("source_key")
                _require(key in sources, f"{stage.get('id')}: unknown source key {key}")
                source = sources[key]
                previous = last_source_id.get(source["session_id"], -1)
                _require(
                    source["message_id"] > previous,
                    "source order reversed or event duplicated",
                )
                last_source_id[source["session_id"]] = source["message_id"]
                if corpus["schema_version"] >= 2:
                    _require(
                        event.get("content") == source["content"],
                        "event is not a verbatim source span",
                    )
                else:
                    _require(
                        event.get("content") in source["content"],
                        "event is not a source span",
                    )
                _require(
                    event.get("role") == source["role"], "source provenance changed"
                )
                if source["role"] == "assistant":
                    _require(
                        event.get("evidence_kind") == "reported",
                        "assistant summary cannot become observed execution",
                    )
                if source["role"] == "tool":
                    _require(
                        event.get("evidence_kind") == "observed",
                        "tool evidence provenance lost",
                    )
                seen.add(key)

            for probe in stage.get("probes", []):
                pid = probe.get("id")
                _require(
                    isinstance(pid, str) and pid not in probe_ids, "duplicate probe"
                )
                probe_ids.add(pid)
                expected = probe.get("expected")
                forbidden = probe.get("forbidden")
                _require(
                    isinstance(expected, dict) and bool(expected),
                    f"{pid}: no expected gold",
                )
                field_total += len(expected)
                _require(
                    isinstance(forbidden, dict) and bool(forbidden),
                    f"{pid}: no forbidden gold",
                )
                for field in set(expected) & set(forbidden):
                    _require(
                        expected[field] not in forbidden[field],
                        f"{pid}: gold contradicts itself",
                    )

                agent_view = probe.get("agent_view")
                required = {"goal", "context", "response_fields"}
                allowed = required | {"field_definitions"}
                _require(
                    isinstance(agent_view, dict)
                    and required <= set(agent_view)
                    and set(agent_view) <= allowed,
                    f"{pid}: bad agent view",
                )
                definitions = agent_view.get("field_definitions")
                if definitions is not None:
                    _require(
                        set(definitions) == set(agent_view["response_fields"]),
                        f"{pid}: field definitions disagree",
                    )
                _require(
                    set(agent_view["response_fields"]) == set(expected),
                    f"{pid}: response fields disagree with gold",
                )
                _require(
                    set(probe.get("evidence_sources", [])) <= seen,
                    f"{pid}: gold uses future or unsupplied evidence",
                )

                if corpus["schema_version"] >= 3:
                    review = probe.get("expanded_history_review")
                    if review is not None:
                        _require(
                            set(review.get("decisive_sources", [])) <= seen,
                            f"{pid}: action gold uses future evidence",
                        )
                    rubric = probe.get("assertion_rubric")
                    if rubric is not None:
                        _require(
                            set(rubric.get("fields", [])) == set(expected),
                            f"{pid}: action rubric fields disagree",
                        )
                    action = probe.get("action_task")
                    if action is not None:
                        view = action.get("agent_view", {})
                        action_required = {
                            "goal",
                            "initial_observation",
                            "inputs",
                            "actions",
                        }
                        action_allowed = action_required | {"field_definitions"}
                        _require(
                            action_required <= set(view)
                            and set(view) <= action_allowed,
                            f"{pid}: private action evidence leaked into agent view",
                        )
                if corpus["schema_version"] == 4:
                    _validate_schema4_probe(
                        pid=pid,
                        probe=probe,
                        agent_view=agent_view,
                        expected=expected,
                        sources=sources,
                        seen=seen,
                        synthetic=synthetic,
                    )
                for field in probe.get("historical_literal_fields", []):
                    _require(
                        field not in expected
                        or expected[field] not in str(agent_view["goal"]),
                        f"{pid}: historical literal leaked into question",
                    )

        if not synthetic:
            probe_count_scenario = sum(len(stage.get("probes", [])) for stage in stages)
            if corpus["schema_version"] >= 4:
                _require(
                    1 <= probe_count_scenario <= 2,
                    f"{case['id']}: schema4 scenario needs one or two probes",
                )
            else:
                _require(
                    probe_count_scenario == 2,
                    f"{case['id']}: each scenario needs two checkpoints",
                )
            _require(
                not case.get("synthetic_modifications"),
                "real corpus cannot carry synthetic evidence",
            )

    if not synthetic:
        _require(len(scenario_ids) == 12, "expected twelve scenarios")
        if corpus["schema_version"] < 4:
            _require(len(probe_ids) == 24, "expected twenty-four probes")
        _require(groups == GROUPS, "missing coverage group")

    if corpus["schema_version"] >= 4:
        if "probe_count" in corpus:
            _require(
                corpus.get("probe_count") == len(probe_ids),
                "probe_count disagrees with the corpus probes",
            )
        if "field_count" in corpus:
            _require(
                corpus.get("field_count") == field_total,
                "field_count disagrees with the corpus fields",
            )

    _require(
        corpus.get("sha256")
        == digest({k: v for k, v in corpus.items() if k != "sha256"}),
        "corpus hash mismatch",
    )


def load_corpus(path: str | Path) -> dict[str, Any]:
    """Load and validate a corpus from disk."""
    corpus = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_corpus(corpus)
    return corpus


def apply_field_contracts(
    probe: dict[str, Any], view: dict[str, Any]
) -> dict[str, Any]:
    """Return ``view`` with render-time field contracts applied without mutating ``probe``."""
    copied = copy.deepcopy(view)
    fields = (probe.get("agent_view") or {}).get("response_fields", [])
    definitions: dict[str, str] = {}
    legacy = TASK_FIELD_CONTRACTS.get("earlier_failure")
    if legacy and "earlier_failure" in fields:
        definitions.update(
            {field: legacy[field] for field in fields if field in legacy}
        )
    probe_definitions = PROBE_FIELD_CONTRACTS.get(probe.get("id", ""), {})
    definitions.update(
        {
            field: probe_definitions[field]
            for field in fields
            if field in probe_definitions
        }
    )
    if not definitions:
        return copied

    existing = copied.get("field_definitions")
    merged = dict(existing) if isinstance(existing, dict) else {}
    for field, definition in definitions.items():
        if not merged.get(field):
            merged[field] = definition
    copied["field_definitions"] = merged

    actions = copied.get("actions")
    if isinstance(actions, dict):
        for field, definition in definitions.items():
            action = actions.get(f"record_{field}")
            if not isinstance(action, dict):
                continue
            effective = merged[field]
            if field == "earlier_failure":
                action["description"] = effective
            else:
                action["description"] = (
                    f"Record {field}. {effective} Use a concise literal value, not an explanation."
                )
    return copied


def lifecycle_rounds(events: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Split stage events into round batches at user-turn boundaries."""
    batches: list[list[dict[str, Any]]] = []
    for event in events:
        public = {
            key: event[key]
            for key in ("role", "content", "evidence_kind", "tool_name", "exit_code")
            if key in event
        }
        if not batches or (event.get("role") == "user" and batches[-1]):
            batches.append([])
        batches[-1].append(public)
    return batches


def public_replay(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Chronological plan: no future evidence, source ids, rubric or answer gold."""
    replay: list[dict[str, Any]] = []
    for stage in case["stages"]:
        replay.append(
            {
                "kind": "ingest",
                "stage_id": stage["id"],
                "events": [
                    {
                        key: event[key]
                        for key in (
                            "role",
                            "content",
                            "evidence_kind",
                            "tool_name",
                            "exit_code",
                        )
                        if key in event
                    }
                    for event in stage["events"]
                ],
                "await_memory_completion": True,
            }
        )
        for probe in stage.get("probes", []):
            action = probe.get("action_task")
            # ``fields`` is the public normal-view field list, never gold.
            # Action probes still expose the full action-view to the provider.
            raw_view = action["agent_view"] if action else probe["agent_view"]
            replay.append(
                {
                    "kind": "action_task" if action else "probe",
                    "probe_id": probe["id"],
                    "agent_view": apply_field_contracts(probe, raw_view),
                    "fields": list(probe["agent_view"]["response_fields"]),
                    "read_only": True,
                    "ingest_answer": False,
                    "fresh_agent_context": True,
                }
            )
    return replay

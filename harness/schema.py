"""Corpus validation for MemROI.

Standard library only. The same validator handles the published real corpus
(12 scenarios / 24 probes / 73 fields) and the synthetic quick-start corpus
(``synthetic: true``, no hardcoded counts).

No proprietary imports, no network, no product code paths.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

GROUPS = {"identity", "knowledge_evolution", "execution", "delivery"}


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


def validate_corpus(corpus: dict[str, Any]) -> None:
    """Validate a real or synthetic memory-lifecycle corpus in place.

    Raises ``ValueError`` with a short reason on the first violation.
    """
    _require(corpus.get("schema_version") in {1, 2, 3}, "unsupported lifecycle schema")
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

                if corpus["schema_version"] == 3:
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
                for field in probe.get("historical_literal_fields", []):
                    _require(
                        field not in expected
                        or expected[field] not in str(agent_view["goal"]),
                        f"{pid}: historical literal leaked into question",
                    )

        if not synthetic:
            _require(
                sum(len(stage.get("probes", [])) for stage in stages) == 2,
                f"{case['id']}: each scenario needs two checkpoints",
            )
            _require(
                not case.get("synthetic_modifications"),
                "real corpus cannot carry synthetic evidence",
            )

    if not synthetic:
        _require(len(scenario_ids) == 12, "expected twelve scenarios")
        _require(len(probe_ids) == 24, "expected twenty-four probes")
        _require(groups == GROUPS, "missing coverage group")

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
            replay.append(
                {
                    "kind": "action_task" if action else "probe",
                    "probe_id": probe["id"],
                    "agent_view": action["agent_view"]
                    if action
                    else probe["agent_view"],
                    "fields": list(probe["agent_view"]["response_fields"]),
                    "read_only": True,
                    "ingest_answer": False,
                    "fresh_agent_context": True,
                }
            )
    return replay

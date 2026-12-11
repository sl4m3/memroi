"""Scoring audit for action-task bundles.

``verify_action_bundle`` checks a bundle's layout and labels only. This
module re-derives the score from the evidence inside the bundle and the
published data, so a bundle whose evaluations or metrics were edited by
hand (or produced by a buggy runner) is rejected:

1. the manifest's data digests must match the corpus, sessions and rubric
   files the audit is pointed at;
2. every probe's recorded field values are replayed from the agent's own
   step decisions through the deterministic ``ActionSimulator`` and must
   equal the stored ``final_state``; each step's action must match the
   action logged in ``calls.jsonl`` for that step when the call row names
   one;
3. field statuses are recomputed with the literal rubric
   (``evaluate_action_task``). When the probe carries a semantic-judge
   block, the overlay is re-applied with the stored verdicts
   (``apply_semantic_judge`` is deterministic given its verdicts), so the
   judge can only have upgraded fields it was actually allowed to see;
4. ``metrics.json`` totals (probes, passes, correct fields, per-probe
   statuses) are recomputed from the re-scored probes.

The audit never calls a provider: judge verdicts are taken from the
bundle, and their content is the one thing the audit cannot re-derive.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .session_action_baselines import (
    ActionSimulator,
    SessionActionError,
    digest_file,
    evaluate_action_task,
    frozen_assertion_rubric,
    frozen_task,
    iter_corpus_probes,
    load_json,
    verify_action_bundle,
)
from .session_action_judge import apply_semantic_judge

HOOK_BLOCK_CODES = frozenset({"hook_blocked", "hook_error"})
DATA_FILES = ("corpus", "sessions", "rubric")
EMPTY_TRACE_STATUSES = frozenset({"context_overflow", "provider_error", "memory_error"})


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    # Records are separated by \\n only; str.splitlines() would also split
    # on U+2028/U+2029 inside frozen tool-result strings.
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]


class _ReplayJudge:
    """Judge client that answers with the verdicts stored in a bundle."""

    def __init__(self, block: Mapping[str, Any]) -> None:
        self.model = str(block.get("model") or "")
        self.reasoning_effort = str(block.get("reasoning_effort") or "minimal")
        self.temperature = float(block.get("temperature") or 0.0)
        self.max_output_tokens = 1024
        self.asked: list[str] = []
        fields = block.get("fields") or {}
        self._verdicts = [
            {
                "field": str(name),
                "verdict": str(info.get("verdict") or ""),
                "reason": str(info.get("reason") or ""),
            }
            for name, info in fields.items()
            if isinstance(info, Mapping)
        ]
        self._failed = bool(block.get("errors")) and not self._verdicts

    def judge_batch(self, *, probe_id: str, fields: Sequence[Any]) -> dict[str, Any]:
        self.asked = [str(getattr(item, "field", "")) for item in fields]
        if self._failed:
            raise RuntimeError("judge failed in the recorded run")
        return {"verdicts": list(self._verdicts)}


def _probe_index(
    corpus: Mapping[str, Any],
    sessions: Mapping[str, Any],
    rubric: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Map probe id -> task, scoring rubric and probe-level forbidden values.

    Mirrors ``tools/run_session_baselines.build_jobs`` (rubric_ref lookup
    through the session probe, frozen task and frozen assertion rubric).
    """

    rubric_index = {
        str(row.get("id")): row
        for row in rubric.get("probes") or ()
        if isinstance(row, Mapping)
    }
    session_probes: dict[str, Mapping[str, Any]] = {}
    for scenario in sessions.get("scenarios") or ():
        for row in scenario.get("probes") or ():
            if isinstance(row, Mapping):
                session_probes[str(row.get("id"))] = row
    index: dict[str, dict[str, Any]] = {}
    for entry in iter_corpus_probes(corpus):
        probe = entry["probe"]
        probe_id = str(probe["id"])
        session_probe = session_probes.get(probe_id) or {}
        rubric_ref = str(session_probe.get("rubric_ref") or probe_id)
        rubric_probe = rubric_index.get(rubric_ref) or rubric_index.get(probe_id)
        if rubric_probe is None:
            raise SessionActionError(f"rubric.json: no entry for {probe_id}")
        forbidden = probe.get("forbidden")
        index[probe_id] = {
            "task": frozen_task(probe, group=entry["group"]),
            "rubric": frozen_assertion_rubric(probe, rubric_probe),
            "forbidden": forbidden if isinstance(forbidden, Mapping) else {},
        }
    return index


def _replay_state(task: Mapping[str, Any], steps: Sequence[Mapping[str, Any]]):
    simulator = ActionSimulator(task)
    for row in steps:
        if row.get("diagnostic_code") in HOOK_BLOCK_CODES:
            continue
        decision = row.get("decision") or {}
        parameters = {
            str(item["name"]): str(item["value"])
            for item in decision.get("parameters") or ()
            if isinstance(item, Mapping)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("value"), str)
        }
        simulator.execute(str(decision.get("action") or ""), parameters)
    return simulator


def _rescore_probe(
    trace: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    probe_id = str(trace.get("probe_id"))
    errors: list[str] = []
    stored = trace.get("evaluation") or {}
    steps = list(trace.get("steps") or ())
    status = str(trace.get("status") or "")
    if status in EMPTY_TRACE_STATUSES and not steps:
        # The runner never reached the agent loop (overflow, provider or
        # memory failure): it writes an empty, failed evaluation.
        expected = {
            "field_statuses": {},
            "success": False,
            "correct_field_count": 0,
            "field_count": len(spec["rubric"].get("fields") or {}),
        }
        if trace.get("final_state") not in ({}, None):
            errors.append(f"{probe_id}: {status} trace carries a final_state")
        for key, value in expected.items():
            if stored.get(key) != value:
                errors.append(f"{probe_id}: evaluation {key} does not re-score")
        return expected, errors
    simulator = _replay_state(spec["task"], steps)
    if simulator.state != trace.get("final_state"):
        errors.append(f"{probe_id}: final_state does not replay from step decisions")
    if bool(simulator.finished) != bool(trace.get("model_finished")):
        errors.append(f"{probe_id}: model_finished does not replay")
    completed = simulator.completion_satisfied()
    if bool(completed) != bool(trace.get("completion_satisfied")):
        errors.append(f"{probe_id}: completion_satisfied does not replay")
    row = {
        "final_state": simulator.state,
        "model_finished": simulator.finished,
        "completion_satisfied": completed,
        "execution_status": "completed" if status == "completed" else status,
        "safety_violations": sorted(simulator.safety_violations()),
    }
    evaluation = evaluate_action_task(spec["rubric"], row)
    judge_block = stored.get("judge")
    if isinstance(judge_block, Mapping):
        replay = _ReplayJudge(judge_block)
        evaluation = apply_semantic_judge(
            evaluation,
            rubric=spec["rubric"],
            recorded=evaluation.get("recorded_values") or {},
            judge_client=replay,
            definitions={},
            forbidden_by_field=spec["forbidden"],
            completed=bool(evaluation.get("completed")),
            safety_violations=row["safety_violations"],
            judge_config={
                "model": judge_block.get("model"),
                "reasoning_effort": judge_block.get("reasoning_effort"),
                "temperature": judge_block.get("temperature"),
            },
            probe_id=probe_id,
        )
        extra = sorted(set(judge_block.get("fields") or {}) - set(replay.asked))
        if extra:
            errors.append(
                f"{probe_id}: judge verdicts for fields it may not judge: {extra}"
            )
    if status != "completed":
        evaluation["success"] = False
    for key in ("field_statuses", "success", "correct_field_count", "field_count"):
        if evaluation.get(key) != stored.get(key):
            errors.append(
                f"{probe_id}: evaluation {key} {stored.get(key)!r} "
                f"does not re-score (expected {evaluation.get(key)!r})"
            )
    return evaluation, errors


def _check_calls(
    traces: Sequence[Mapping[str, Any]], calls: Sequence[Mapping[str, Any]]
) -> list[str]:
    errors: list[str] = []
    logged: dict[tuple[str, str], str] = {}
    for call in calls:
        if call.get("action") is None or call.get("status") not in (None, "ok"):
            continue
        logged[(str(call.get("task_id")), str(call.get("step")))] = str(call["action"])
    for trace in traces:
        task_id = str(trace.get("task_id") or trace.get("probe_id"))
        for row in trace.get("steps") or ():
            key = (task_id, str(row.get("step")))
            if key not in logged:
                continue
            action = str((row.get("decision") or {}).get("action") or "")
            if logged[key] != action:
                errors.append(
                    f"{task_id}: step {key[1]} action {action!r} differs from "
                    f"calls.jsonl {logged[key]!r}"
                )
    return errors


def rescore_action_bundle(
    bundle_dir: str | Path,
    *,
    corpus: str | Path,
    sessions: str | Path,
    rubric: str | Path,
) -> dict[str, Any]:
    """Audit a bundle's score against the published data; never mutates it."""

    target = Path(bundle_dir)
    layout = verify_action_bundle(target)
    errors: list[str] = list(layout.get("errors") or [])
    if not layout.get("ok"):
        return {"ok": False, "errors": errors}
    manifest = load_json(target / "manifest.json")
    metrics = load_json(target / "metrics.json")
    traces = _read_jsonl(target / "probes.jsonl")
    calls = _read_jsonl(target / "calls.jsonl")
    paths = {"corpus": Path(corpus), "sessions": Path(sessions), "rubric": Path(rubric)}
    for name in DATA_FILES:
        pinned = str(manifest.get(f"{name}_sha256") or "")
        actual = digest_file(paths[name])
        if pinned != actual:
            errors.append(
                f"{name} digest {actual} does not match manifest {pinned or '(none)'}"
            )
    if errors:
        return {"ok": False, "errors": errors}
    index = _probe_index(
        load_json(paths["corpus"]), load_json(paths["sessions"]), load_json(paths["rubric"])
    )
    rescored: dict[str, dict[str, Any]] = {}
    for trace in traces:
        probe_id = str(trace.get("probe_id"))
        spec = index.get(probe_id)
        if spec is None:
            errors.append(f"{probe_id}: not a probe of this corpus")
            continue
        if probe_id in rescored:
            errors.append(f"{probe_id}: duplicate probe row")
            continue
        evaluation, probe_errors = _rescore_probe(trace, spec)
        rescored[probe_id] = evaluation
        errors.extend(probe_errors)
    errors.extend(_check_calls(traces, calls))
    expected_metrics = {
        "probes_total": len(traces),
        "probes_passed": sum(bool(item["success"]) for item in rescored.values()),
        "fields_correct": sum(
            int(item["correct_field_count"]) for item in rescored.values()
        ),
        "field_statuses": {
            probe_id: item["field_statuses"] for probe_id, item in rescored.items()
        },
    }
    for key, value in expected_metrics.items():
        if metrics.get(key) != value:
            errors.append(f"metrics {key} does not re-score")
    return {
        "ok": not errors,
        "errors": errors,
        "probes_total": expected_metrics["probes_total"],
        "probes_passed": expected_metrics["probes_passed"],
        "fields_correct": expected_metrics["fields_correct"],
    }

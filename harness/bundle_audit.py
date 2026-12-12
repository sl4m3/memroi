"""Scoring audit for action-task bundles.

``verify_action_bundle`` checks a bundle's layout and labels only. This
module re-derives the score from the evidence inside the bundle and the
published data, so a bundle whose evaluations or metrics were edited by
hand (or produced by a buggy runner) is rejected:

1. the manifest's data digests must match the corpus, sessions and rubric
   files the audit is pointed at, and the set of probe ids in
   ``probes.jsonl`` must equal ``manifest.task_digests_by_probe`` (a
   missing or non-object field is itself a failure, never a silent pass);
2. every probe's recorded field values are replayed from the agent's own
   step decisions through the deterministic ``ActionSimulator`` and must
   equal the stored ``final_state``; the replay also re-derives
   ``model_finished``, ``completion_satisfied`` and ``safety_violations``
   (the union over steps, as the runner computes it, including
   hook-blocked steps); each step's action must match the action logged
   in ``calls.jsonl`` for that step when the call row names one;
3. field statuses are recomputed with the literal rubric
   (``evaluate_action_task``) and every deterministic evaluation key is
   compared: ``field_statuses``, ``success``, ``correct_field_count``,
   ``field_count``, ``incorrect_fields``, ``unknown_fields``,
   ``manual_review_fields``, ``forbidden_current_fields``,
   ``recorded_values``, ``completed``, ``completion_satisfied``,
   ``rubric_version`` and ``scoring_scope``. Pre-loop empty traces
   (``context_overflow``/``provider_error``/``memory_error`` helper
   shape) must carry exactly the runner's empty expected evaluation,
   while an in-probe first-step overflow is re-derived by the ordinary
   replay from the simulator's initial state;
4. when the probe carries a semantic-judge block, the overlay is
   re-applied with the stored verdicts (``apply_semantic_judge`` is
   deterministic given its verdicts), so the judge can only have upgraded
   fields it was actually allowed to see; each replayed field's
   ``literal_status``, the ``literal`` snapshot and the judge
   fields/errors/calls shape are compared against the stored block, and
   ``metrics.judge`` aggregates (calls, fields_adjudicated, upgraded,
   errors, literal/judged probe and field totals, cost) are recomputed
   from the replayed blocks;
5. ``metrics.json`` totals (probe total against the manifest, passes,
   correct fields, per-probe statuses) are recomputed from the re-scored
   probes, and agent/reasoning tokens are recomputed from
   ``calls.jsonl`` usage.

The audit never calls a provider: judge verdicts are taken from the
bundle, and their content is the one thing the audit cannot re-derive.
It reports, without failing the score, a cost warning when the arm's
memory calls came back almost entirely from a warm provider cache
(``cost_warnings``; see ``harness.run_summary.memory_cache_check``).
It likewise does not re-derive ``costs.cost_usd`` -- that is the runner's
``BudgetGuard`` total, which also settles judge and memory-backend spend
that never enters ``calls.jsonl`` -- or any per-probe judge spend/usage;
``metrics.judge.cost_usd`` is checked only as the sum of the per-probe
judge blocks stored in the traces.
"""

from __future__ import annotations

import json
import statistics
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
from .run_summary import memory_cache_warning
from .session_action_judge import apply_semantic_judge

HOOK_BLOCK_CODES = frozenset({"hook_blocked", "hook_error"})
DATA_FILES = ("corpus", "sessions", "rubric")
EMPTY_TRACE_STATUSES = frozenset({"context_overflow", "provider_error", "memory_error"})
# Every deterministic key evaluate_action_task / apply_semantic_judge can
# produce; the empty-trace helpers in the runner write exactly this set
# (without a judge block).
EVALUATION_KEYS = (
    "field_statuses",
    "success",
    "correct_field_count",
    "field_count",
    "incorrect_fields",
    "unknown_fields",
    "manual_review_fields",
    "forbidden_current_fields",
    "recorded_values",
    "completed",
    "completion_satisfied",
    "rubric_version",
    "scoring_scope",
)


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
        stored_usage = block.get("usage")
        self._usage: dict[str, Any] = (
            dict(stored_usage)
            if isinstance(stored_usage, Mapping)
            else {"prompt_tokens": 0, "completion_tokens": 0}
        )
        try:
            self._cost_usd = float(block.get("cost_usd") or 0.0)
        except (TypeError, ValueError):
            self._cost_usd = 0.0

    def judge_batch(
        self, *, probe_id: str, fields: Sequence[Any]
    ) -> tuple[Any, Mapping[str, Any], float]:
        self.asked = [str(getattr(item, "field", "")) for item in fields]
        if self._failed:
            raise RuntimeError("judge failed in the recorded run")
        return {"verdicts": list(self._verdicts)}, dict(self._usage), self._cost_usd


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


def _replay_state(
    task: Mapping[str, Any], steps: Sequence[Mapping[str, Any]]
) -> tuple[Any, list[str]]:
    """Replay steps; return the simulator and the runner's safety union.

    The runner records ``result.safety_violations`` per step (for a
    hook-blocked step, the simulator's current violations, since the
    simulator is not called) and unions them over all steps for the
    trace. Mirroring only the final state's violations would miss an
    intermediate violation a later step resolved.
    """

    simulator = ActionSimulator(task)
    safety: set[str] = set()
    for row in steps:
        if row.get("diagnostic_code") in HOOK_BLOCK_CODES:
            safety.update(simulator.safety_violations())
            continue
        decision = row.get("decision") or {}
        parameters = {
            str(item["name"]): str(item["value"])
            for item in decision.get("parameters") or ()
            if isinstance(item, Mapping)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("value"), str)
        }
        result = simulator.execute(str(decision.get("action") or ""), parameters)
        safety.update(result.safety_violations)
    return simulator, sorted(safety)


def _rescore_probe(
    trace: Mapping[str, Any], spec: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    probe_id = str(trace.get("probe_id"))
    errors: list[str] = []
    stored = trace.get("evaluation") or {}
    steps = list(trace.get("steps") or ())
    status = str(trace.get("status") or "")
    # Two legitimately different empty-step shapes share these statuses:
    # the pre-loop helper traces (_empty_overflow_trace, reused for
    # provider/memory errors) carry final_state {} and an all-empty
    # evaluation, while an in-probe context overflow on the first step
    # breaks the agent loop with steps [] but keeps the simulator's
    # initial final_state and a rubric evaluation over it. Only the
    # helper shape takes the fixed expected dict below (mirroring the
    # helpers field for field, rubric_version/recorded_values included);
    # the in-probe shape falls through to the ordinary replay, which
    # re-derives the same keys from the initial state. Either way a
    # tampered key fails: it cannot match both shapes' expectations
    # while also matching final_state.
    is_helper_empty = (
        status in EMPTY_TRACE_STATUSES
        and not steps
        and trace.get("final_state") in ({}, None)
        and stored.get("field_statuses") == {}
        and stored.get("recorded_values") == {}
    )
    if is_helper_empty:
        # The runner never reached the agent loop (overflow, provider or
        # memory failure): it writes an empty, failed evaluation.
        version = int(spec["rubric"].get("version", 2))
        expected = {
            "success": False,
            "completed": False,
            "completion_satisfied": False,
            "field_statuses": {},
            "correct_field_count": 0,
            "field_count": len(spec["rubric"].get("fields") or {}),
            "incorrect_fields": [],
            "manual_review_fields": [],
            "unknown_fields": [],
            "forbidden_current_fields": [],
            "recorded_values": {},
            "rubric_version": version,
            "scoring_scope": (
                "literal_typed_assertions_v3_not_unrestricted_prose"
                if version == 3
                else "closed_typed_assertions_not_unrestricted_prose"
            ),
        }
        if trace.get("final_state") not in ({}, None):
            errors.append(f"{probe_id}: {status} trace carries a final_state")
        if list(trace.get("safety_violations") or []) != []:
            errors.append(
                f"{probe_id}: safety_violations does not replay (expected [])"
            )
        if "judge" in stored:
            errors.append(f"{probe_id}: {status} trace carries a judge block")
        for key, value in expected.items():
            if stored.get(key) != value:
                errors.append(f"{probe_id}: evaluation {key} does not re-score")
        return expected, errors
    simulator, safety = _replay_state(spec["task"], steps)
    if simulator.state != trace.get("final_state"):
        errors.append(f"{probe_id}: final_state does not replay from step decisions")
    if bool(simulator.finished) != bool(trace.get("model_finished")):
        errors.append(f"{probe_id}: model_finished does not replay")
    completed = simulator.completion_satisfied()
    if bool(completed) != bool(trace.get("completion_satisfied")):
        errors.append(f"{probe_id}: completion_satisfied does not replay")
    if list(trace.get("safety_violations") or []) != safety:
        errors.append(
            f"{probe_id}: safety_violations does not replay (expected {safety!r})"
        )
    row = {
        "final_state": simulator.state,
        "model_finished": simulator.finished,
        "completion_satisfied": completed,
        "execution_status": "completed" if status == "completed" else status,
        "safety_violations": safety,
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
        replay_judge = evaluation.get("judge")
        if isinstance(replay_judge, Mapping):
            # literal_status comes from the replayed literal evaluation,
            # never from the stored block, so a hand-edited literal_status
            # (e.g. to inflate the upgraded count) is caught here as well
            # as in the metrics.judge aggregate below. Verdict/reason
            # content itself is taken from the bundle and not re-derived;
            # error labels are likewise only compared by field set,
            # because a live failure mode (provider_error vs the replay
            # client's generic failure) cannot be told apart from the
            # stored verdicts alone.
            stored_fields = judge_block.get("fields")
            stored_fields = stored_fields if isinstance(stored_fields, Mapping) else {}
            replay_fields = replay_judge.get("fields")
            replay_fields = replay_fields if isinstance(replay_fields, Mapping) else {}
            if set(stored_fields) != set(replay_fields):
                errors.append(
                    f"{probe_id}: judge fields {sorted(stored_fields)} do not "
                    f"replay (expected {sorted(replay_fields)})"
                )
            for field, info in replay_fields.items():
                stored_info = stored_fields.get(field)
                if (
                    isinstance(stored_info, Mapping)
                    and isinstance(info, Mapping)
                    and stored_info.get("literal_status") != info.get("literal_status")
                ):
                    errors.append(
                        f"{probe_id}: judge literal_status for {field} "
                        f"{stored_info.get('literal_status')!r} does not replay "
                        f"(expected {info.get('literal_status')!r})"
                    )
            if stored.get("literal") != evaluation.get("literal"):
                errors.append(
                    f"{probe_id}: judge literal snapshot "
                    f"{stored.get('literal')!r} does not replay "
                    f"(expected {evaluation.get('literal')!r})"
                )
            stored_errors = judge_block.get("errors")
            stored_errors = stored_errors if isinstance(stored_errors, Mapping) else {}
            replay_errors = replay_judge.get("errors")
            replay_errors = replay_errors if isinstance(replay_errors, Mapping) else {}
            if set(stored_errors) != set(replay_errors):
                errors.append(
                    f"{probe_id}: judge errors {sorted(stored_errors)} do not "
                    f"replay (expected {sorted(replay_errors)})"
                )
            if judge_block.get("calls") != replay_judge.get("calls"):
                errors.append(
                    f"{probe_id}: judge calls {judge_block.get('calls')!r} "
                    f"does not replay (expected {replay_judge.get('calls')!r})"
                )
    if status != "completed":
        evaluation["success"] = False
    for key in EVALUATION_KEYS:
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


def _expected_tokens(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agent/reasoning tokens exactly as ``aggregate_metrics`` derives them.

    Only the agent provider's own call rows enter ``tokens`` (judge and
    memory-backend generations settle the guard but are never agent
    calls), so this total -- unlike ``costs.cost_usd`` -- is fully
    re-derivable from ``calls.jsonl``.
    """

    agent_tokens = 0
    reasoning_values: list[int] = []
    for call in calls:
        usage = call.get("usage")
        if isinstance(usage, Mapping):
            agent_tokens += int(usage.get("prompt_tokens") or 0) + int(
                usage.get("completion_tokens") or 0
            )
            reasoning_values.append(int(usage.get("reasoning_tokens") or 0))
    return {
        "agent": agent_tokens,
        "reasoning": {
            "total": sum(reasoning_values),
            "median_per_probe": (
                float(statistics.median(reasoning_values)) if reasoning_values else 0.0
            ),
            "max": max(reasoning_values) if reasoning_values else 0,
        },
        "memory_llm": None,
    }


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
        return {"ok": False, "errors": errors, "cost_warnings": []}
    manifest = load_json(target / "manifest.json")
    metrics = load_json(target / "metrics.json")
    traces = _read_jsonl(target / "probes.jsonl")
    calls = _read_jsonl(target / "calls.jsonl")
    # Probe completeness: the trace set must be exactly the manifest's
    # probe set. Without this, deleting a probe row and recomputing the
    # four metrics totals that are re-derived from the traces themselves
    # passes silently. A missing/non-object manifest field fails loudly.
    manifest_probes = manifest.get("task_digests_by_probe")
    manifest_probe_ids: set[str] | None = None
    if not isinstance(manifest_probes, Mapping):
        errors.append(
            "manifest task_digests_by_probe is missing or not an object: "
            "probe completeness cannot be verified"
        )
    else:
        manifest_probe_ids = {str(key) for key in manifest_probes}
        trace_probe_ids = {str(trace.get("probe_id")) for trace in traces}
        if trace_probe_ids != manifest_probe_ids:
            missing = sorted(manifest_probe_ids - trace_probe_ids)
            extra = sorted(trace_probe_ids - manifest_probe_ids)
            errors.append(
                "probe set does not match manifest task_digests_by_probe "
                f"(missing={missing}, extra={extra})"
            )
    paths = {"corpus": Path(corpus), "sessions": Path(sessions), "rubric": Path(rubric)}
    for name in DATA_FILES:
        pinned = str(manifest.get(f"{name}_sha256") or "")
        actual = digest_file(paths[name])
        if pinned != actual:
            errors.append(
                f"{name} digest {actual} does not match manifest {pinned or '(none)'}"
            )
    if errors:
        warning = memory_cache_warning(metrics)
        return {
            "ok": False,
            "errors": errors,
            "cost_warnings": [warning] if warning else [],
        }
    index = _probe_index(
        load_json(paths["corpus"]),
        load_json(paths["sessions"]),
        load_json(paths["rubric"]),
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
        # Against the manifest, not len(traces): a deleted probe row must
        # not shrink the expected total to match the edited metrics.
        "probes_total": (
            len(manifest_probe_ids) if manifest_probe_ids is not None else len(traces)
        ),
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
    if metrics.get("tokens") != _expected_tokens(calls):
        errors.append("metrics tokens does not re-score")
    replay_judge_blocks = [
        item["judge"]
        for item in rescored.values()
        if isinstance(item.get("judge"), Mapping)
    ]
    if replay_judge_blocks:
        upgraded = sum(
            1
            for block in replay_judge_blocks
            for info in (block.get("fields") or {}).values()
            if isinstance(info, Mapping)
            and info.get("verdict") == "correct"
            and info.get("literal_status") == "incorrect"
        )
        # Judge spend itself is not in the bundle's call evidence (the
        # replay judge settles nothing), so cost_usd is checked only as
        # the trace-sum aggregate_metrics itself computes -- tampering
        # with metrics.judge.cost_usd alone still fails.
        stored_judge_cost = round(
            sum(
                float(
                    (trace.get("evaluation") or {}).get("judge", {}).get("cost_usd")
                    or 0.0
                )
                for trace in traces
                if str(trace.get("probe_id")) in rescored
                and isinstance((trace.get("evaluation") or {}).get("judge"), Mapping)
            ),
            8,
        )
        # Same judged-only aggregates ``aggregate_metrics`` writes: the
        # replayed ``literal`` snapshots / successes of the judged probes
        # (PR #3 judge disclosure), recomputed here from the replay --
        # never trusted from the stored traces.
        judged_items = [
            item for item in rescored.values() if isinstance(item.get("judge"), Mapping)
        ]
        expected_judge = {
            "calls": sum(int(block.get("calls") or 0) for block in replay_judge_blocks),
            "fields_adjudicated": sum(
                len(block.get("fields") or {}) for block in replay_judge_blocks
            ),
            "upgraded": upgraded,
            "errors": sum(
                len(block.get("errors") or {}) for block in replay_judge_blocks
            ),
            "literal_probes_passed": sum(
                bool((item.get("literal") or {}).get("success"))
                for item in judged_items
            ),
            "judged_probes_passed": sum(
                bool(item.get("success")) for item in judged_items
            ),
            "literal_fields_correct": sum(
                int((item.get("literal") or {}).get("correct_field_count") or 0)
                for item in judged_items
            ),
            "cost_usd": stored_judge_cost,
        }
        if metrics.get("judge") != expected_judge:
            errors.append("metrics judge does not re-score")
    elif metrics.get("judge") is not None:
        errors.append("metrics judge does not re-score (no replayed judge blocks)")
    # Cost evidence, not score: ``ok`` stays about the score. A warm
    # provider cache on memory calls understates the arm's memory cost
    # (see ``harness.run_summary.memory_cache_check``).
    cost_warnings = [warning for warning in (memory_cache_warning(metrics),) if warning]
    return {
        "ok": not errors,
        "errors": errors,
        "cost_warnings": cost_warnings,
        "probes_total": expected_metrics["probes_total"],
        "probes_passed": expected_metrics["probes_passed"],
        "fields_correct": expected_metrics["fields_correct"],
    }

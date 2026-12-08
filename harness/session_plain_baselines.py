"""Offline-first runner for canonical plain Chat Completions baselines.

Every probe is one provider call: system, optional memory, one reduced user
message. Sources are ``sessions.json`` + ``rubric.json``; the corpus file is
only hashed when supplied and is never needed to build a job.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import median
from typing import Any

from . import session_schema as ss
from .session_action_baselines import (
    BUNDLE_FILES,
    DEFAULT_CONTEXT_BUDGET_TOKENS,
    DEFAULT_LANGUAGE,
    DEFAULT_TOP_K,
    MEMORY_INJECTION_TOKEN_BUDGET,
    ContextOverflow,
    FTS5_DEVIATION,
    FTS5_TEMPLATE,
    SessionActionError,
    canonical_json,
    digest_file,
    digest_json,
    digest_text,
    load_json,
    reasoning_style,
    write_bundle,
    _TOOL_RE,
)
from .session_action_providers import BudgetExceeded, ProviderError
from .session_plain_protocol import (
    PLAIN_PROTOCOL,
    PLAIN_PROTOCOL_VERSION,
    PLAIN_SYSTEM_PROMPT,
    PROMPT_POLICY,
    REDUCER_VERSION,
    SESSION_SCHEMA_VERSION,
    build_plain_conversation,
)
from .session_plain_providers import create_plain_chat_provider
from .session_plain_scoring import EXTRACTOR_VERSION, evaluate_plain_answer

VALID_ARMS = ("no_memory", "raw_history", "sqlite_fts5")
UNPARSEABLE_POLICY = "unparseable_is_manual_review_not_incorrect"
_FORBIDDEN_KEYS = {
    "expected",
    "forbidden",
    "accepted",
    "evidence_sources",
    "evidence_kind",
    "source_key",
    "is_error",
    "exit_code",
    "synthetic",
    "rubric_ref",
    "timestamp",
    "wall_clock",
}


def _empty_evaluation(job: Mapping[str, Any]) -> dict[str, Any]:
    fields = list((job.get("rubric_probe") or {}).get("fields") or {})
    return {
        "success": False,
        "completed": False,
        "field_statuses": {str(name): "manual_review" for name in fields},
        "correct_field_count": 0,
        "field_count": len(fields),
        "incorrect_fields": [],
        "manual_review_fields": [str(name) for name in fields],
        "forbidden_current_fields": [],
        "recorded_values": {},
        "rubric_version": 1,
        "unparseable": True,
        "parse_mode": "empty",
        "unparseable_reason": "no_provider_answer",
        "extra_keys": [],
        "ignored_lines": [],
        "extracted_values": {},
        "answer_digest": digest_text(""),
        "extractor_version": EXTRACTOR_VERSION,
        "scoring_scope": "deterministic_extraction_from_plain_text",
    }


def _error_trace(job: Mapping[str, Any], arm: str, status: str, exc: Exception) -> dict:
    return {
        "probe_id": job["probe_id"],
        "protocol": PLAIN_PROTOCOL,
        "arm": arm,
        "status": status,
        "conversation": [],
        "steps": [],
        "evaluation": _empty_evaluation(job),
        "memory_injection_tokens": 0,
        "memory_injected_item_count": 0,
        "memory_injection_omitted_count": 0,
        "injection_role": None,
        "injection_role_fallback": None,
        "context_overflow_count": int(status == "context_overflow"),
        "prompt_policy": PROMPT_POLICY,
        "prompt_reducer_version": REDUCER_VERSION,
        "prompt_reduction": None,
        "fts5": {},
        "error": str(exc)[:500],
    }


def build_jobs(
    config: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Build jobs from schema v3 sessions and its rubric; no corpus needed."""

    sessions = ss.load_sessions(config["sessions"], config["rubric"])
    rubric = load_json(config["rubric"])
    hashes = {
        "sessions": digest_file(config["sessions"]),
        "rubric": digest_file(config["rubric"]),
    }
    if config.get("corpus"):
        hashes["corpus"] = digest_file(config["corpus"])
    rubric_index = {str(row["id"]): row for row in rubric.get("probes") or []}
    scenario_index = {str(row["id"]): row for row in sessions.get("scenarios") or []}
    jobs: list[dict[str, Any]] = []
    for probe in ss.iter_probes(sessions):
        probe_id = str(probe["id"])
        scenario = scenario_index.get(probe_id.split("-")[0])
        if scenario is None:
            scenario = next(
                (
                    item
                    for item in sessions["scenarios"]
                    if any(p["id"] == probe_id for p in item["probes"])
                ),
                None,
            )
        if scenario is None:
            raise SessionActionError(f"sessions.json: no scenario for {probe_id}")
        messages = ss.probe_messages(scenario, probe_id)
        rubric_ref = str(probe.get("rubric_ref") or probe_id)
        rubric_probe = rubric_index.get(rubric_ref)
        if rubric_probe is None:
            raise SessionActionError(f"rubric.json: no entry for {probe_id}")
        jobs.append(
            {
                "probe_id": probe_id,
                "scenario_id": str(scenario["id"]),
                "probe": dict(probe),
                "rubric": rubric,
                "rubric_probe": rubric_probe,
                "messages": messages,
                "fields": list((rubric_probe.get("fields") or {}).keys()),
            }
        )
    return jobs, hashes


def run_plain_probe(
    *,
    job: Mapping[str, Any],
    arm: str,
    provider: Any,
    config: Mapping[str, Any],
    built: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run exactly one provider step and score its free-text answer."""

    if built is None:
        built = build_plain_conversation(
            messages=job["messages"],
            probe_message=job["probe"]["user_message"],
            arm=arm,
            language=str(config.get("language") or DEFAULT_LANGUAGE),
            top_k=int(config.get("top_k") or DEFAULT_TOP_K),
            injection_budget_tokens=int(
                config.get("memory_injection_budget_tokens")
                or MEMORY_INJECTION_TOKEN_BUDGET
            ),
            context_budget_tokens=int(
                config.get("context_budget_tokens") or DEFAULT_CONTEXT_BUDGET_TOKENS
            ),
        )
    wire = built["conversation"]
    reduction = built["prompt_reduction"]
    content = provider.respond(
        wire,
        probe_id=job["probe_id"],
        arm=arm,
        prompt_reduction=reduction,
        injection_role=built["injection_role"],
        injected_item_count=built["injected_item_count"],
        step=1,
    )
    record = provider.records[-1] if getattr(provider, "records", None) else {}
    evaluation = evaluate_plain_answer(
        job["rubric_probe"], content, rubric=job["rubric"]
    )
    status = "unparseable" if evaluation["unparseable"] else "completed"
    if record.get("status") == "failed":
        status = "provider_error"
    trace = {
        "probe_id": job["probe_id"],
        "protocol": PLAIN_PROTOCOL,
        "arm": arm,
        "status": status,
        "conversation": wire,
        "steps": [
            {
                "step": 1,
                "prompt_digest": digest_text(built["prompt"]),
                "messages_digest": digest_json(wire),
                "response_digest": evaluation["answer_digest"],
                "injection_role": built["injection_role"],
                "injected_item_count": built["injected_item_count"],
            }
        ],
        "evaluation": evaluation,
        "memory_injection_tokens": built["memory"]["tokens"],
        "memory_injected_item_count": built["injected_item_count"],
        "memory_injection_omitted_count": built["memory"]["omitted_count"],
        "injection_role": built["injection_role"],
        "injection_role_fallback": record.get("injection_role_fallback"),
        "context_overflow_count": 0,
        "prompt_policy": PROMPT_POLICY,
        "prompt_reducer_version": REDUCER_VERSION,
        "prompt_reduction": reduction,
        "fts5": built["memory"]["diagnostics"] if arm == "sqlite_fts5" else {},
        "answer_digest": evaluation["answer_digest"],
    }
    return {"trace": trace, "calls": [record] if record else []}


def build_manifest(
    *,
    config: Mapping[str, Any],
    jobs: Sequence[Mapping[str, Any]],
    hashes: Mapping[str, str],
    calls: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    query_digests = {
        job["probe_id"]: digest_text(job["probe"]["user_message"]) for job in jobs
    }
    removals = {
        job["probe_id"]: [
            item["kind"]
            for item in (job.get("prompt_reduction") or {}).get("removed", [])
        ]
        for job in jobs
    }
    fallbacks = [
        item
        for item in calls
        if item.get("injection_role_fallback") == "developer->system"
    ]
    return {
        "schema_version": 1,
        "protocol": PLAIN_PROTOCOL,
        "protocol_version": PLAIN_PROTOCOL_VERSION,
        "session_schema_version": SESSION_SCHEMA_VERSION,
        "prompt_policy": PROMPT_POLICY,
        "prompt_reducer_version": REDUCER_VERSION,
        "prompt_reduction_summary": removals,
        "language": str(config.get("language") or DEFAULT_LANGUAGE),
        "sessions_sha256": hashes.get("sessions", ""),
        "rubric_sha256": hashes.get("rubric", ""),
        "corpus_sha256": hashes.get("corpus", ""),
        "source_hashes": dict(hashes),
        "tokenizer_method": "benchmark_tokens",
        "tokenizer_pattern": _TOOL_RE.pattern,
        "context_budget_tokens": int(
            config.get("context_budget_tokens") or DEFAULT_CONTEXT_BUDGET_TOKENS
        ),
        "context_budget_policy": "model_context_window",
        "memory_injection_budget_tokens": int(
            config.get("memory_injection_budget_tokens")
            or MEMORY_INJECTION_TOKEN_BUDGET
        ),
        "top_k": int(config.get("top_k") or DEFAULT_TOP_K),
        "injection_role": "developer"
        if any(item.get("injection_role") == "developer" for item in calls)
        else None,
        "injection_role_fallback": ("developer->system" if fallbacks else None),
        "injection_role_fallback_count": len(fallbacks),
        "reasoning": {"style": reasoning_style(config.get("base_url"))},
        "arms": list(config.get("arms") or []),
        "provider": str(config.get("provider") or "recording_mock"),
        "mode": str(config.get("mode") or "offline"),
        "self_test": str(config.get("mode") or "offline") == "offline",
        "fts5": {
            "template_digest": digest_text(FTS5_TEMPLATE),
            "deviation": FTS5_DEVIATION,
            "fallback": False,
            "query_digest": digest_json(query_digests),
            "query_digests_by_probe": query_digests,
        },
        "unparseable_policy": UNPARSEABLE_POLICY,
        "extractor_version": EXTRACTOR_VERSION,
        "system_prompt_digest": digest_text(
            "plain:"
            + str(config.get("language") or DEFAULT_LANGUAGE)
            + ":"
            + PLAIN_SYSTEM_PROMPT
        ),
    }


def aggregate_metrics(
    *,
    arm: str,
    traces: Sequence[Mapping[str, Any]],
    calls: Sequence[Mapping[str, Any]],
    mode: str,
    guard: Any,
) -> dict[str, Any]:
    evaluations = [row["evaluation"] for row in traces]
    reasoning_values = [
        int((item.get("usage") or {}).get("reasoning_tokens") or 0) for item in calls
    ]
    total = lambda name: sum(int(row.get(name) or 0) for row in traces)
    return {
        "arm": arm,
        "protocol": PLAIN_PROTOCOL,
        "probes_total": len(traces),
        "probes_passed": sum(bool(item["success"]) for item in evaluations),
        "field_statuses": {
            str(row.get("probe_id") or index): item["field_statuses"]
            for index, (row, item) in enumerate(zip(traces, evaluations))
        },
        "unparseable_count": sum(bool(item.get("unparseable")) for item in evaluations),
        "parse_modes": [item.get("parse_mode") for item in evaluations],
        "correct_field_count": sum(item["correct_field_count"] for item in evaluations),
        "incorrect_fields": [
            {"probe_id": row.get("probe_id"), "fields": item["incorrect_fields"]}
            for row, item in zip(traces, evaluations)
            if item["incorrect_fields"]
        ],
        "manual_review_fields": [
            {"probe_id": row.get("probe_id"), "fields": item["manual_review_fields"]}
            for row, item in zip(traces, evaluations)
            if item["manual_review_fields"]
        ],
        "forbidden_current_fields": [
            {
                "probe_id": row.get("probe_id"),
                "fields": item["forbidden_current_fields"],
            }
            for row, item in zip(traces, evaluations)
            if item["forbidden_current_fields"]
        ],
        "memory_injection_tokens": total("memory_injection_tokens"),
        "memory_injected_item_count": total("memory_injected_item_count"),
        "memory_injection_omitted_count": total("memory_injection_omitted_count"),
        "context_overflow_count": total("context_overflow_count"),
        "injection_role_fallback_count": sum(
            item.get("injection_role_fallback") == "developer->system" for item in calls
        ),
        "provider_calls": len(calls),
        "tokens": {
            "agent": sum(
                int((item.get("usage") or {}).get("prompt_tokens") or 0)
                + int((item.get("usage") or {}).get("completion_tokens") or 0)
                for item in calls
            ),
            "reasoning": {
                "total": sum(reasoning_values),
                "median_per_probe": (
                    float(median(reasoning_values)) if reasoning_values else 0.0
                ),
                "max": max(reasoning_values) if reasoning_values else 0,
            },
            "memory_llm": None,
        },
        "costs": {
            "cost_usd": round(guard.spent_usd, 8),
            "cost_scope": "agent_only",
            "memory_cost_status": "not_applicable",
        },
        "budget_guard": guard.as_dict(),
        "self_test": mode == "offline",
    }


def _walk_keys(value: Any) -> Any:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def verify_plain_bundle(bundle_dir: str | Path) -> dict[str, Any]:
    """Lightweight verifier for the four-file plain bundle layout."""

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
        # JSONL records are separated by \n only. str.splitlines() also
        # splits on U+2028/U+2029, which appear literally inside frozen
        # tool-result strings and would truncate a record.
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
        "session_schema_version",
        "prompt_policy",
        "sessions_sha256",
        "rubric_sha256",
        "source_hashes",
        "fts5",
        "extractor_version",
        "unparseable_policy",
        "reasoning",
    )
    errors.extend(f"manifest missing {key}" for key in required if key not in manifest)
    if manifest.get("protocol") != PLAIN_PROTOCOL:
        errors.append("unexpected plain protocol label")
    if manifest.get("session_schema_version") != SESSION_SCHEMA_VERSION:
        errors.append("unexpected session schema version")
    if manifest.get("prompt_policy") != PROMPT_POLICY:
        errors.append("unexpected prompt policy")
    if metrics.get("probes_total") != len(probes):
        errors.append("metrics probes_total does not match probes.jsonl")
    arm = str(metrics.get("arm") or "")
    if arm not in VALID_ARMS:
        errors.append("unknown arm in metrics")
    error_statuses = {"context_overflow", "provider_error", "budget_exceeded"}
    completed = [row for row in probes if row.get("status") not in error_statuses]
    if len(calls) != len(completed):
        errors.append("one call per completed probe is required")
    for index, row in enumerate(probes):
        if row.get("status") in error_statuses:
            if row.get("conversation") or row.get("steps"):
                errors.append(f"probe {index}: error trace must have no wire")
            continue
        steps = row.get("steps") or []
        if len(steps) != 1 or steps[0].get("step") != 1:
            errors.append(f"probe {index}: exactly one step is required")
        conversation = row.get("conversation") or []
        if not conversation or conversation[-1].get("role") != "user":
            errors.append(f"probe {index}: conversation must end with user")
        elif steps and steps[0].get("prompt_digest") != digest_text(
            str(conversation[-1].get("content") or "")
        ):
            errors.append(f"probe {index}: final prompt digest mismatch")
        developers = [item for item in conversation if item.get("role") == "developer"]
        if arm == "sqlite_fts5":
            if len(developers) > 1:
                errors.append(f"probe {index}: more than one developer injection")
        elif developers:
            errors.append(f"probe {index}: unexpected developer message")
        injected = int(row.get("memory_injected_item_count") or 0)
        if arm == "no_memory" and injected != 0:
            errors.append(f"probe {index}: no_memory injection count != 0")
        if arm == "raw_history" and injected != max(0, len(conversation) - 2):
            errors.append(f"probe {index}: raw_history injection count mismatch")
        if arm == "sqlite_fts5" and injected > int(manifest.get("top_k") or 0):
            errors.append(f"probe {index}: fts5 injection exceeds top_k")
    for call in calls:
        if call.get("protocol") != PLAIN_PROTOCOL or call.get("step") != 1:
            errors.append("call record missing plain protocol or step=1")
        if call.get("response_format") is not None:
            errors.append("plain call record must not carry response_format")
    for payload in (*probes, *calls):
        leaked = sorted(set(_walk_keys(payload)) & _FORBIDDEN_KEYS)
        if leaked:
            errors.append(f"forbidden keys in bundle: {leaked}")
    return {"ok": not errors, "errors": errors}


def run_arm(
    config: Mapping[str, Any],
    arm: str,
    jobs: Sequence[Mapping[str, Any]],
    hashes: Mapping[str, str],
    guard: Any,
) -> dict[str, Any]:
    provider = create_plain_chat_provider(
        dict(config),
        guard=guard,
        mock_reject_probe_ids=set(config.get("mock_reject_probe_ids") or ()),
    )
    traces: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    try:
        for job in jobs:
            try:
                built = build_plain_conversation(
                    messages=job["messages"],
                    probe_message=job["probe"]["user_message"],
                    arm=arm,
                    language=str(config.get("language") or DEFAULT_LANGUAGE),
                    top_k=int(config.get("top_k") or DEFAULT_TOP_K),
                    injection_budget_tokens=int(
                        config.get("memory_injection_budget_tokens")
                        or MEMORY_INJECTION_TOKEN_BUDGET
                    ),
                    context_budget_tokens=int(
                        config.get("context_budget_tokens")
                        or DEFAULT_CONTEXT_BUDGET_TOKENS
                    ),
                )
            except ContextOverflow as exc:
                traces.append(_error_trace(job, arm, "context_overflow", exc))
                continue
            start = len(provider.records)
            try:
                result = run_plain_probe(
                    job=job,
                    arm=arm,
                    provider=provider,
                    config=config,
                    built=built,
                )
            except BudgetExceeded as exc:
                traces.append(_error_trace(job, arm, "budget_exceeded", exc))
                calls.extend(provider.records[start:])
                break
            except ProviderError as exc:
                traces.append(_error_trace(job, arm, "provider_error", exc))
                calls.extend(provider.records[start:])
                continue
            traces.append(result["trace"])
            calls.extend(result["calls"])
    finally:
        close = getattr(provider, "close", None)
        if callable(close):
            close()

    manifest_jobs = []
    for job in jobs:
        reduction = build_plain_conversation(
            messages=job["messages"],
            probe_message=job["probe"]["user_message"],
            arm="no_memory",
            language=str(config.get("language") or DEFAULT_LANGUAGE),
        )["prompt_reduction"]
        manifest_jobs.append({**job, "prompt_reduction": reduction})
    manifest = build_manifest(
        config=config, jobs=manifest_jobs, hashes=hashes, calls=calls
    )
    metrics = aggregate_metrics(
        arm=arm, traces=traces, calls=calls, mode=config["mode"], guard=guard
    )
    bundle = write_bundle(
        Path(config["out_dir"]) / config["name"] / arm,
        manifest=manifest,
        metrics=metrics,
        probes=traces,
        calls=calls,
    )
    return {
        "arm": arm,
        "bundle": str(bundle),
        "verification": verify_plain_bundle(bundle),
        "probes_passed": metrics["probes_passed"],
        "probes_total": metrics["probes_total"],
    }


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    jobs, hashes = build_jobs(config)
    config = dict(config)
    if config.get("max_calls") is None:
        config["max_calls"] = len(jobs)
    from tools.run_session_baselines import ensure_api_key, validate_config

    validate_config(config)
    ensure_api_key(config)
    Path(config["out_dir"]).mkdir(parents=True, exist_ok=True)
    results = []
    for arm in config["arms"]:
        guard = _make_guard(config)
        results.append(run_arm(config, arm, jobs, hashes, guard))
    return {
        "name": config["name"],
        "protocol": PLAIN_PROTOCOL,
        "mode": config["mode"],
        "provider": config["provider"],
        "self_test": config["mode"] == "offline",
        "probes_total": len(jobs),
        "arms": results,
    }


def _make_guard(config: Mapping[str, Any]) -> Any:
    from .session_action_providers import BudgetGuard

    return BudgetGuard(
        max_calls=int(config["max_calls"]),
        budget_cap_usd=float(config.get("budget_cap_usd") or 0.0),
    )
